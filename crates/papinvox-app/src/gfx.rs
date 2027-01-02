//! The GPU half of the runtime: device, renderer and the work of one frame,
//! shared by the window and by offscreen rendering ([`Offscreen`]).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use crate::pace::Pace;
use papinvox_render::Renderer;

use crate::autoscale::AutoScale;
use crate::{Config, Engine, Game, LoadStep};

/// Distant land sent to the graphics card in a frame: the near land's new
/// window (up to 150 MB, every few seconds of running) takes most of a
/// second, the coarse levels wait for it. Eight at once, and eight more for
/// those, took 2 to 3 ms of the frames it went on in, on either side.
const LAND_BYTES: usize = 3 << 20;

/// Device, queue and renderer, and what keeps them in step with the engine.
pub struct Gfx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: Renderer,
    pub adapter_info: wgpu::AdapterInfo,
    /// Format of the frames drawn.
    pub format: wgpu::TextureFormat,
    /// Output size in pixels.
    pub size: (u32, u32),
    /// Wait for the display (window only).
    pub vsync: bool,
    looks: Looks,
    pipelines: Option<Pipelines>,
    /// Frames handed over that the graphics card has not finished.
    under_way: Arc<AtomicU32>,
}

/// Where the appearance recipes come from, and when the file was last read.
struct Looks {
    path: Option<PathBuf>,
    extra: String,
    watch: bool,
    applied: Option<SystemTime>,
    checked: Instant,
    enabled: bool,
}

/// The recipes to draw with (the file's or the built-in ones, then the
/// extra ones) and where they come from.
fn looks_source(l: &mut Looks) -> Result<(String, String), String> {
    let (mut src, from) = match &l.path {
        Some(p) => {
            l.applied = std::fs::metadata(p).and_then(|m| m.modified()).ok();
            (std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?, p.display().to_string())
        }
        None => (papinvox_render::looks::DEFAULT_LOOKS.to_string(), "the built-in recipes".to_string()),
    };
    // line numbers in errors count on from the file into the extra recipes
    src.push('\n');
    src.push_str(&l.extra);
    Ok((src, from))
}

/// The compiled pipelines, kept in the land cache's folder between starts:
/// the first start compiles them (some 25 s on a laptop's GPU), later ones
/// read them back in a third of a second. Only where the driver can
/// (Vulkan); `PAPINVOX_CACHE=off` keeps none.
struct Pipelines {
    cache: wgpu::PipelineCache,
    store: papinvox_core::cache::Store,
    key: u64,
    /// Bytes of the driver's data on disk: it only ever grows.
    kept: usize,
}

impl Pipelines {
    const KIND: &'static str = "pipelines";
    const MAGIC: &'static [u8; 8] = b"PVXPIPE1";

    /// Those of the shaders drawing with the recipes `looks`. Other shaders
    /// have a file of their own, and the store lets the oldest files go.
    fn open(device: &wgpu::Device, adapter: &wgpu::AdapterInfo, looks: &str) -> Option<Self> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let name = wgpu::util::pipeline_cache_key(adapter)?;
        let store = crate::land_cache::store()?;
        let key = papinvox_core::cache::key(&[Self::KIND.as_bytes(), name.as_bytes(), papinvox_render::shader_sources().as_bytes(), looks.as_bytes()]);
        let data = store.read(Self::KIND, key).and_then(|b| Self::unwrap(&b).map(<[u8]>::to_vec));
        // SAFETY: the data is only ever what `get_data` gave for this
        // adapter, checked whole above (a damaged file is not used); wgpu
        // and the driver check the rest, and with `fallback` an outdated
        // file (another driver, another wgpu) starts an empty cache.
        let cache = unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("pipelines"), data: data.as_deref(), fallback: true }) };
        Some(Self { cache, store, key, kept: data.map_or(0, |d| d.len()) })
    }

    /// The driver's data under a checksum of it.
    fn wrap(data: &[u8]) -> Vec<u8> {
        let mut b = Vec::with_capacity(data.len() + 16);
        b.extend_from_slice(Self::MAGIC);
        b.extend_from_slice(&papinvox_core::cache::key(&[data]).to_le_bytes());
        b.extend_from_slice(data);
        b
    }

    fn unwrap(bytes: &[u8]) -> Option<&[u8]> {
        let rest = bytes.strip_prefix(Self::MAGIC.as_slice())?;
        let (sum, data) = rest.split_at_checked(8)?;
        (sum == papinvox_core::cache::key(&[data]).to_le_bytes()).then_some(data)
    }

    /// Write what the cache holds now, if anything was added.
    fn keep(&mut self, renderer: &Renderer) {
        let Some(data) = renderer.pipeline_cache_data().filter(|d| d.len() != self.kept) else { return };
        match self.store.write(Self::KIND, self.key, &Self::wrap(&data)) {
            Ok(()) => self.kept = data.len(),
            Err(e) => eprintln!("pipeline cache: not kept ({e})"),
        }
    }
}

impl Drop for Gfx {
    /// Keep the compiled pipelines for the next start, those made in the
    /// background since this one too.
    fn drop(&mut self) {
        if let Some(p) = &mut self.pipelines {
            self.renderer.wait_for_pipelines();
            p.keep(&self.renderer);
        }
    }
}

/// The graphics as far as they go before there is a world to draw: all that
/// is compiled, which is what takes long.
pub(crate) struct Ready {
    renderer: Renderer,
    looks: Looks,
    pipelines: Option<Pipelines>,
    /// The materials that it was compiled for.
    materials: Vec<(papinvox_core::world::MaterialId, String)>,
}

impl Ready {
    pub(crate) fn new(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        adapter: &wgpu::AdapterInfo,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        config: &Config,
    ) -> Result<Self, String> {
        let materials = papinvox_core::material::registered_keys();
        let mut looks = Looks {
            path: config.looks.clone(),
            extra: config.extra_looks.clone(),
            watch: config.watch_looks,
            applied: None,
            checked: Instant::now(),
            enabled: true,
        };
        let (recipes, from) = looks_source(&mut looks)?;
        let mut pipelines = Pipelines::open(device, adapter, &recipes);
        let cache = pipelines.as_ref().map(|p| p.cache.clone());
        let (renderer, _) = Renderer::without_world(device, queue, format, size, &recipes, cache).map_err(|e| format!("appearance recipes ({from}):{e}"))?;
        if let Some(p) = &mut pipelines {
            p.keep(&renderer);
        }
        Ok(Self { renderer, looks, pipelines, materials })
    }
}

impl Gfx {
    /// An adapter (able to draw to `surface`, if given) and a device on it;
    /// with `timestamps`, GPU pass times when the adapter has them (they cost
    /// a little each frame: offscreen measuring runs only).
    pub(crate) fn device(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface>,
        timestamps: bool,
    ) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            force_fallback_adapter: false,
        }))
        .ok_or("no GPU adapter")?;
        // (kept between starts where the driver can: see `Pipelines`)
        let mut features = wgpu::Features::PIPELINE_CACHE;
        if timestamps {
            features |= wgpu::Features::TIMESTAMP_QUERY;
            if surface.is_none() {
                features |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
            }
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("device"),
                required_features: adapter.features() & features,
                required_limits: adapter.limits(),
                // blocks of 8 to 64 MB instead of 128 to 512: everything
                // large here has a block of its own either way
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))
        .map_err(|e| format!("device: {e}"))?;
        Ok((adapter, device, queue))
    }

    pub(crate) fn new(
        (device, queue, adapter_info): (wgpu::Device, wgpu::Queue, wgpu::AdapterInfo),
        format: wgpu::TextureFormat,
        size: (u32, u32),
        engine: &mut Engine,
        config: &Config,
        ready: Option<Ready>,
    ) -> Result<Self, String> {
        let make = || Ready::new((&device, &queue), &adapter_info, format, size, config);
        // (what was compiled before a material was registered does not know it)
        let ready = ready.filter(|r| r.materials == papinvox_core::material::registered_keys()).map_or_else(make, Ok)?;
        let Ready { mut renderer, looks, pipelines, .. } = ready;
        renderer.take_world(&device, &queue, engine.grid());
        renderer.render_scale = config.render_scale.clamp(0.25, 1.0);
        renderer.resize(&device, size);
        // the renderer was built from the current grid (and levels, if any)
        engine.take_uploads();
        engine.take_lod_changes();
        renderer.set_lod(&device, &queue, engine.lod());
        renderer.set_near(&device, &queue, engine.near());
        engine.gpu_info = crate::engine::GpuInfo {
            adapter: format!("{} ({:?})", adapter_info.name, adapter_info.backend),
            output_size: size,
            internal_size: renderer.internal_size(),
            render_scale: renderer.render_scale,
            scale_limit: renderer.render_scale,
            vsync: config.vsync,
            auto_scale: config.auto_scale,
            looks_enabled: true,
            ..Default::default()
        };
        renderer.reset_history();
        renderer.set_looks_enabled(&queue, looks.enabled);
        Ok(Self { device, queue, renderer, adapter_info, format, size, vsync: config.vsync, looks, pipelines, under_way: Arc::default() })
    }

    /// The recipe file changed: draw with it, or with a mistake in it say
    /// so and stay with the last good recipes.
    fn load_looks(&mut self, engine: &mut Engine) {
        let loaded = looks_source(&mut self.looks).and_then(|(src, from)| match self.renderer.set_looks(&self.device, &self.queue, &src) {
            Ok((n, gr)) => Ok(format!("appearance recipes loaded: {n} recipes, {gr} gradients ({from})")),
            Err(e) => Err(format!("{from}:{e}")),
        });
        if loaded.is_ok() {
            self.renderer.reset_history();
            self.renderer.set_looks_enabled(&self.queue, self.looks.enabled);
        }
        engine.status = loaded.unwrap_or_else(|e| format!("error in the appearance recipes, keeping the previous ones: {e}"));
        println!("{}", engine.status);
    }

    pub(crate) fn adapt_scale(&mut self, engine: &mut Engine, scale: &mut AutoScale, dt: f64, now: Instant) {
        self.renderer.set_live_times(true);
        if let Some(enabled) = engine.view.auto_scale.take() {
            engine.gpu_info.auto_scale = enabled;
            let target = scale.target_s;
            *scale = AutoScale::new(scale.max);
            scale.target_s = target;
        }
        if let Some(s) = engine.view.render_scale {
            scale.max = s;
        }
        engine.gpu_info.scale_limit = scale.max;
        let gpu = self.renderer.live_pass_times(&self.device);
        engine.gpu_info.gpu_ms = gpu.map(|t| t.total() as f32);
        // the trace and the glass grow with the traced pixels, the rest does not
        let gpu = gpu.map(|t| ((t.trace + t.glass + t.water) / 1000.0, (t.particles + t.taa + t.blit) / 1000.0));
        // by the GPU's time also behind the pause menu (the world is still drawn)
        if engine.view.render_scale.is_none() && engine.gpu_info.auto_scale && (gpu.is_some() || !engine.paused()) {
            let cpu = now.elapsed().as_secs_f64();
            engine.view.render_scale = scale.update(engine.gpu_info.render_scale, dt, cpu, gpu);
        }
    }

    /// Carry out the engine's requests and reload a changed recipe file.
    /// Returns true when the window surface must be configured again (vsync).
    pub(crate) fn service(&mut self, engine: &mut Engine) -> bool {
        let req = std::mem::take(&mut engine.view);
        let mut reconfigure = false;
        if req.rebuild {
            // (compiled once, with the recipes in use)
            let cache = self.pipelines.as_ref().map(|p| p.cache.clone());
            self.renderer = looks_source(&mut self.looks)
                .and_then(|(src, _)| Renderer::with_looks(&self.device, &self.queue, self.format, engine.grid(), self.size, &src, cache))
                .map(|(renderer, _)| renderer)
                .unwrap_or_else(|e| {
                    engine.status = format!("error in the appearance recipes, drawing with the built-in ones: {e}");
                    println!("{}", engine.status);
                    Renderer::new(&self.device, &self.queue, self.format, engine.grid(), self.size)
                });
            let scale = engine.gpu_info.render_scale;
            if scale > 0.0 {
                self.renderer.render_scale = scale;
                self.renderer.resize(&self.device, self.size);
            }
            engine.take_uploads();
            engine.take_lod_changes();
            engine.take_near_change();
            self.renderer.set_lod(&self.device, &self.queue, engine.lod());
            self.renderer.set_near(&self.device, &self.queue, engine.near());
            self.renderer.set_looks_enabled(&self.queue, self.looks.enabled);
        }
        if let Some(s) = req.render_scale {
            self.renderer.render_scale = s.clamp(0.25, 1.0);
            self.renderer.resize(&self.device, self.size);
        }
        if let Some(on) = req.looks_enabled {
            self.looks.enabled = on;
            self.renderer.set_looks_enabled(&self.queue, on);
            self.renderer.reset_history();
        }
        if let Some(v) = req.vsync {
            self.vsync = v;
            reconfigure = true;
        }
        if req.clear_effects {
            self.renderer.effects.clear(&self.queue);
            self.renderer.grass.clear();
        }
        if req.reset_history {
            self.renderer.reset_history();
        }
        // the recipe file: looked at twice a second
        if self.looks.watch && self.looks.checked.elapsed().as_secs_f32() >= 0.5 {
            self.looks.checked = Instant::now();
            if let Some(p) = &self.looks.path {
                let stamp = std::fs::metadata(p).and_then(|m| m.modified()).ok();
                if stamp.is_some() && stamp != self.looks.applied {
                    self.load_looks(engine);
                }
            }
        }
        reconfigure
    }

    /// Resize the output.
    pub fn resize(&mut self, size: (u32, u32)) {
        self.size = (size.0.max(1), size.1.max(1));
        self.renderer.resize(&self.device, self.size);
    }

    /// Resize the output and tell the engine (its [`crate::GpuInfo`]).
    pub(crate) fn resize_for(&mut self, engine: &mut Engine, size: (u32, u32)) {
        self.resize(size);
        engine.gpu_info.output_size = self.size;
        engine.gpu_info.internal_size = self.renderer.internal_size();
        engine.gpu_info.gust = self.renderer.gust_at(engine.camera.pos, engine.settings.wind + engine.settings.storm.gale);
    }

    /// One frame of the loading screen into `view` while the first view is
    /// built (see [`Engine::load_view`]): what is built goes to the GPU
    /// whole. `before`: the steps already done ahead of these. True once it
    /// is all built and sent: the next frame can be drawn.
    pub fn draw_loading(&mut self, engine: &mut Engine, view: &wgpu::TextureView, before: &[&str], seconds: f32) -> bool {
        let state = engine.load_view();
        let r = &mut self.renderer;
        let change = engine.take_terrain_change();
        for up in engine.take_uploads() {
            r.apply_upload_as(&self.device, &self.queue, engine.grid(), &up, change);
        }
        let (fresh, lod_ups) = engine.take_lod_changes();
        match (fresh, engine.lod()) {
            (true, Some(lod)) => r.stage_lod(&self.device, lod),
            (true, None) => r.set_lod(&self.device, &self.queue, None),
            _ => {}
        }
        if let Some(lod) = engine.lod() {
            for (k, up) in &lod_ups {
                r.apply_lod_upload(&self.device, &self.queue, lod, *k, up);
            }
            r.upload_lod(&self.queue, lod, usize::MAX);
        }
        if engine.take_near_change() {
            r.stage_near(&self.device, engine.near());
        }
        let near_ups = engine.take_near_uploads();
        if let Some(near) = engine.near() {
            for up in &near_ups {
                r.apply_near_upload(&self.device, &self.queue, near, up, change);
            }
            r.upload_near(&self.queue, near, usize::MAX);
        }
        let ready = state.built() && !r.uploads_pending();
        let step = |done: bool, now: bool| match (done, now) {
            (true, _) => LoadStep::Done,
            (false, true) => LoadStep::Now,
            _ => LoadStep::Later,
        };
        let mut steps: Vec<(&str, LoadStep)> = before.iter().map(|s| (*s, LoadStep::Done)).collect();
        steps.push(("Building the distant land", step(state.far, true)));
        steps.push(("Building the land round you", step(state.near, true)));
        steps.push(("Sending it to the graphics card", step(ready, state.built())));
        engine.ui.begin(self.size);
        engine.loading_page(&steps, seconds);
        r.draw_ui(&self.device, &self.queue, view, &engine.ui);
        ready
    }

    /// Is the graphics card still at the frame before the last one drawn?
    pub fn busy(&self) -> bool {
        self.under_way() > 1
    }

    /// Frames sent to the graphics card that it has not drawn yet.
    pub fn under_way(&self) -> u32 {
        self.device.poll(wgpu::Maintain::Poll);
        self.under_way.load(Relaxed)
    }

    /// Send the engine's changes to the GPU and draw one frame into `view`.
    /// `alpha`: how far the clock is between the last tick and the next.
    pub fn draw(&mut self, engine: &mut Engine, alpha: f32, frame: u32, view: &wgpu::TextureView) {
        let r = &mut self.renderer;
        let upload_start = r.uploads().total_bytes;
        let change = engine.take_terrain_change();
        for up in engine.take_uploads() {
            r.apply_upload_as(&self.device, &self.queue, engine.grid(), &up, change);
        }
        // Distant land, built in the background: new windows go up a slice a
        // frame, the old ones drawn meanwhile. The land in fine cells round
        // the eye goes before the coarse levels.
        engine.want_lod();
        if engine.take_near_change() {
            r.stage_near(&self.device, engine.near());
        }
        let near_ups = engine.take_near_uploads();
        let mut near_waits = false;
        if let Some(near) = engine.near() {
            for up in &near_ups {
                r.apply_near_upload(&self.device, &self.queue, near, up, change);
            }
            near_waits = r.upload_near(&self.queue, near, LAND_BYTES);
        }
        let (fresh, lod_ups) = engine.take_lod_changes();
        match (fresh, engine.lod()) {
            (true, Some(lod)) => r.stage_lod(&self.device, lod),
            (true, None) => r.set_lod(&self.device, &self.queue, None),
            _ => {}
        }
        if let Some(lod) = engine.lod() {
            for (k, up) in &lod_ups {
                r.apply_lod_upload(&self.device, &self.queue, lod, *k, up);
            }
            if !near_waits {
                r.upload_lod(&self.queue, lod, LAND_BYTES);
            }
        }
        r.set_near_lights(engine.near());
        r.set_currents(&self.queue, &engine.sim.sight.chart);
        let poses = engine.render_poses(alpha);
        r.set_body_poses(&self.device, &self.queue, engine.grid(), &poses);
        let nature = &engine.sim.nature;
        let wind = nature.mean_wind(engine.sim.tick);
        r.set_air(wind, nature.vortices(engine.sim.tick));
        if wind != glam::Vec3::ZERO {
            r.shelter_flames(|at| engine.sim.shelter(at, wind));
        }
        r.emit(&engine.effects.emitters);
        let camera = engine.shaken_camera(alpha);
        let ripple_center = engine.camera.pos + engine.camera.forward() * (8.0 * Engine::cells_per_metre());

        let pushers = engine.grass_pushers(engine.settings.time);
        r.set_grass_pushers(&pushers);
        r.set_cloths(engine.sim.cloths.iter(), engine.camera.pos, engine.cloths_between(alpha), engine.settings.dt);
        let aspect = self.size.0 as f32 / self.size.1.max(1) as f32;
        engine.settings.under_water = engine.sim.world.water_over(engine.camera.pos);
        r.render_frame(
            &self.device,
            &self.queue,
            view,
            &camera,
            aspect,
            &engine.settings,
            frame,
            Some(&engine.ui),
            Some((ripple_center, engine.settings.dt, &engine.effects.impacts)),
        );
        self.under_way.fetch_add(1, Relaxed);
        let done = self.under_way.clone();
        self.queue.on_submitted_work_done(move || _ = done.fetch_sub(1, Relaxed));
        engine.effects.begin_frame();
        let info = &mut engine.gpu_info;
        info.internal_size = r.internal_size();
        info.output_size = self.size;
        info.upload_bytes = r.uploads().total_bytes - upload_start;
        info.render_scale = r.render_scale;
        info.vsync = self.vsync;
        info.looks_enabled = self.looks.enabled;
    }
}

/// Where the processor's time of a frame went ([`Offscreen::live_frame`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveFrame {
    /// Seconds of simulation that came due and were dropped.
    pub dropped_s: f64,
    /// Seconds in which a tick was due and waited for another thread: the
    /// water, the land, the search for loose parts, their bodies
    /// ([`papinvox_core::sim::Wait`]).
    pub held_s: [f64; papinvox_core::sim::Wait::COUNT],
    /// The ticks, [`Engine::frame`] and the drawing (ms).
    pub ticks_ms: f64,
    pub frame_ms: f64,
    pub draw_ms: f64,
    /// The ticks the frame did not wait for, while the graphics card was at
    /// the one before.
    pub after_ms: f64,
}

/// The runtime without a window: the same frame loop drawn into a texture,
/// for screenshots, benchmarks, scripted runs and tests on a GPU.
pub struct Offscreen {
    pub gfx: Gfx,
    tex: wgpu::Texture,
    pace: Pace,
    scale: AutoScale,
    last_frame: Instant,
    frame: u32,
    /// The frames the graphics card may not have drawn yet, oldest first.
    ahead: VecDeque<wgpu::SubmissionIndex>,
}

/// Frames off screen go at most this far ahead of the graphics card, as the
/// display holds those of a window back. The driver takes memory for each of
/// them and keeps it: unchecked, a few hundred frames took over a gigabyte.
const FRAMES_AHEAD: usize = 2;

impl Offscreen {
    /// A device and an RGBA8 sRGB target of `size` pixels.
    pub fn new(engine: &mut Engine, size: (u32, u32), config: &Config) -> Result<Self, String> {
        let instance = papinvox_render::instance();
        let (adapter, device, queue) = Gfx::device(&instance, None, true)?;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let gfx = Gfx::new((device, queue, adapter.get_info()), format, size, engine, config, None)?;
        let mut scale = AutoScale::new(config.render_scale);
        scale.target_s = 1.0 / f64::from(config.target_fps.max(1.0));
        Ok(Self { gfx, tex, pace: Pace::default(), scale, last_frame: Instant::now(), frame: 0, ahead: VecDeque::new() })
    }

    /// The frame drawn last.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.tex
    }

    /// Restart the frame clock (after a pause: the time in between is not
    /// simulated).
    pub fn reset_clock(&mut self) {
        self.pace = Pace::default();
        self.last_frame = Instant::now();
    }

    /// Run the window's tick budget and adaptive resolution offscreen.
    /// Enables asynchronous GPU timings for this renderer.
    pub fn live_frame<G: Game>(&mut self, engine: &mut Engine, game: &mut G) -> LiveFrame {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64();
        self.last_frame = now;
        let (before, held) = (self.pace.dropped_s, self.pace.held_s);
        let ms = |from: Instant| from.elapsed().as_secs_f64() * 1000.0;
        self.pace.begin(engine, game, dt);
        let ticks_ms = ms(now);
        let frame = Instant::now();
        engine.frame(game, dt as f32);
        let frame_ms = ms(frame);
        let draw = Instant::now();
        self.gfx.adapt_scale(engine, &mut self.scale, dt, now);
        self.present(engine, self.pace.alpha);
        let draw_ms = ms(draw);
        let after = Instant::now();
        self.pace.after(engine, game, || self.gfx.busy());
        let held_s = std::array::from_fn(|k| self.pace.held_s[k] - held[k]);
        let after_ms = ms(after);
        self.hold_back();
        LiveFrame { dropped_s: self.pace.dropped_s - before, held_s, ticks_ms, frame_ms, draw_ms, after_ms }
    }

    /// Render the current state after caller-paced ticks (e.g. a fixed
    /// benchmark sequence). Includes the same view updates as a live frame.
    pub fn draw_frame<G: Game>(&mut self, engine: &mut Engine, game: &mut G, alpha: f32, dt: f32) {
        engine.show_world(None);
        engine.frame(game, dt);
        self.present(engine, alpha);
        self.hold_back();
    }

    /// Wait for the graphics card when it is more than [`FRAMES_AHEAD`]
    /// frames behind.
    fn hold_back(&mut self) {
        while self.ahead.len() > FRAMES_AHEAD {
            let Some(oldest) = self.ahead.pop_front() else { return };
            self.gfx.device.poll(wgpu::Maintain::WaitForSubmissionIndex(oldest));
        }
    }

    pub(crate) fn present(&mut self, engine: &mut Engine, alpha: f32) {
        // no sound off screen
        engine.sounds.clear();
        self.gfx.service(engine);
        let view = self.tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.gfx.draw(engine, alpha, self.frame, &view);
        // (nothing more to do: its number is that of the frame's end)
        self.ahead.push_back(self.gfx.queue.submit([]));
        self.frame = self.frame.wrapping_add(1);
    }

    /// Read the last frame back: RGBA8, rows top to bottom.
    pub fn read_rgba(&self) -> Vec<u8> {
        let (w, h) = self.gfx.size;
        let (device, queue) = (&self.gfx.device, &self.gfx.queue);
        let row = (w * 4).div_ceil(256) * 256;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let data = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let s = (y * row) as usize;
            rgba.extend_from_slice(&data[s..s + (w * 4) as usize]);
        }
        rgba
    }

    /// Write the last frame to `path` as a BMP file.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        let (w, h) = self.gfx.size;
        save_bmp(path, (w, h), &self.read_rgba())
    }
}

/// Write an RGBA8 image, rows top to bottom, to `path` as a BMP file.
pub fn save_bmp(path: impl AsRef<std::path::Path>, (w, h): (u32, u32), rgba: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, bmp(w, h, rgba))
}

/// An RGBA8 image, rows top to bottom, as a 24-bit BMP file.
fn bmp(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let row = (w * 3).next_multiple_of(4);
    let size = 54 + row * h;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(b"BM");
    // file size, reserved, offset of the pixels; header size, width, height
    for v in [size, 0, 54, 40, w, h] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    // one plane of 24 bits, uncompressed
    out.extend_from_slice(&[1, 0, 24, 0]);
    out.resize(54, 0);
    for line in rgba.chunks_exact(4 * w as usize).rev() {
        out.extend(line.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]));
        // every line fills whole words
        out.extend_from_slice(&[0; 3][..(row - 3 * w) as usize]);
    }
    out
}
