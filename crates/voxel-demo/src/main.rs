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
//!   R render scale  V vsync  F5 save (checkpoint + replay log)  F9 load
//!   P counters

mod play;

use std::path::PathBuf;
use std::time::Instant;

use glam::{IVec3, Vec3, Vec4};
use voxel_app::{Config, Engine, Game, KeyCode};
use voxel_core::effects::{Emitter, Kind};
use voxel_core::gen::{generate_world, GenParams, Scene};
use voxel_core::material::{catalog, PLACEABLE};
use voxel_core::player::Player;
use voxel_core::sim::{parse_replay, write_replay, Command, Sim, DT};
use voxel_core::world::{EditShape, AIR};
use voxel_render::{Camera, FrameSettings, Renderer};

const REACH_M: f32 = 16.0;

const TAU_8: f32 = std::f32::consts::TAU / 8.0;

const SAVE_PATH: &str = "saves/quick.replay";
const CHECKPOINT_PATH: &str = "saves/quick.vxs";
/// The appearance recipes the demo uses and watches by default.
const LOOKS_PATH: &str = "assets/looks.txt";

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
    sun_angle: f32,
    /// Frame times (ms) since the title was last written.
    frame_times: Vec<f32>,
    last_title: Instant,
    /// The title line last written and the message in it (the engine's and
    /// the game's own messages arrive in [`Engine::status`]).
    shown: String,
    message: String,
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
        let s = world.stats();
        let t = Instant::now();
        let mut e = Engine::with_chunks(world, params.chunks);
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
            Scene::Landscape => bridge_camera(&params),
            Scene::Specimens { .. } => Camera::look_at(
                Vec3::new(size.x * 0.5, 4.0 * 10.0 * params.res as f32, -2.0),
                Vec3::new(size.x * 0.5, 2.5 * 10.0 * params.res as f32, size.z * 0.5),
                60.0,
            ),
        };
        e.controls.brush = 3 * params.res;
        let demo = Demo {
            params,
            sun_angle: 0.6,
            frame_times: Vec::with_capacity(512),
            last_title: Instant::now(),
            shown: String::new(),
            message: String::new(),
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
    /// F5: checkpoint of the whole state (terrain changes, water, bodies) plus
    /// the command log as a replay, both replaced atomically.
    fn save(&self, e: &mut Engine) {
        let _ = std::fs::create_dir_all("saves");
        let t = Instant::now();
        let bytes = voxel_core::save::write_checkpoint(&e.sim, &self.params);
        let text = format!("{}{}", voxel_core::sim::save_header(self.params.seed, e.sim.support_on_place), write_replay(&e.sim.log));
        let res = voxel_core::save::write_atomic(std::path::Path::new(CHECKPOINT_PATH), &bytes)
            .and_then(|_| voxel_core::save::write_atomic(std::path::Path::new(SAVE_PATH), text.as_bytes()));
        e.status = match res {
            Ok(_) => format!("saved: tick {}, {:.1} MiB, {} ms", e.sim.tick, bytes.len() as f64 / (1 << 20) as f64, t.elapsed().as_millis()),
            Err(err) => format!("save failed: {err}"),
        };
        println!("{}", e.status);
    }

    /// F9: load the checkpoint; without one, replay the command log.
    fn load(&self, e: &mut Engine) {
        let t = Instant::now();
        // a checkpoint of this scene loads over the running world: unchanged
        // chunks are taken from it and only the rest goes to the GPU
        let (sim, fresh, stages) = match std::fs::read(CHECKPOINT_PATH) {
            Ok(bytes) => match voxel_core::save::read_checkpoint_with(&bytes, Some((&mut e.sim.world, &self.params))) {
                Ok((sim, info)) => {
                    if info.params.chunks != self.params.chunks || info.params.seed != self.params.seed {
                        e.status =
                            format!("the save belongs to another world (seed {}, {} chunks); the file was not changed", info.params.seed, info.params.chunks);
                        println!("{}", e.status);
                        return;
                    }
                    let stages = info.stages.iter().map(|(n, ms)| format!("{n} {ms:.0}")).collect::<Vec<_>>().join(", ");
                    (sim, Some(info.fresh), stages)
                }
                Err(err) => {
                    e.status = err;
                    println!("{}", e.status);
                    return;
                }
            },
            Err(_) => match self.replay_save() {
                Ok(sim) => (sim, None, String::new()),
                Err(err) => {
                    e.status = err;
                    println!("{}", e.status);
                    return;
                }
            },
        };
        let cpu_ms = t.elapsed().as_millis();
        e.replace_sim(sim, fresh);
        e.status = format!(
            "loaded: tick {}, {} bodies, rev {}, {} ms (CPU {cpu_ms} ms: {stages})",
            e.sim.tick,
            e.sim.bodies.len(),
            e.sim.world.revision,
            t.elapsed().as_millis()
        );
        println!("{}", e.status);
    }

    /// Older saves: regenerate and replay the command log.
    fn replay_save(&self) -> Result<Sim, String> {
        let text = std::fs::read_to_string(SAVE_PATH).map_err(|_| "no save".to_string())?;
        voxel_core::sim::check_save_header(&text)?;
        let cmds = parse_replay(&text).map_err(|e| format!("cannot read the save: {e}"))?;
        let mut sim = Sim::new(generate_world(&self.params));
        sim.support_on_place = voxel_core::sim::save_support_on_place(&text);
        for c in &cmds {
            sim.submit_timed(c.clone());
        }
        let last = cmds.iter().map(|c| c.tick).max().unwrap_or(0);
        while sim.tick <= last {
            sim.step();
        }
        Ok(sim)
    }

    /// The title line, four times a second: frame rate, position, mode,
    /// material, brush, simulation counters and the last message.
    fn update_title(&mut self, e: &mut Engine) {
        if e.status != self.shown {
            // a new message from the engine or the demo
            self.message = std::mem::take(&mut e.status);
        }
        if self.last_title.elapsed().as_secs_f32() >= 0.25 || self.shown.is_empty() {
            self.last_title = Instant::now();
            let mut ft = std::mem::take(&mut self.frame_times);
            ft.sort_by(f32::total_cmp);
            let avg = if ft.is_empty() { 0.0 } else { ft.iter().sum::<f32>() / ft.len() as f32 };
            let p95 = ft.get(((ft.len() as f32) * 0.95) as usize).copied().unwrap_or(0.0);
            let c = &e.controls;
            let selected = c.materials.get(c.selected).copied().unwrap_or(0);
            let mat = voxel_core::material::get(selected).map_or("?", |m| m.name);
            let p = e.camera.pos * voxel_core::voxel_size_m();
            let modes = ["", " | step heatmap", " | normals", " | depth", " | surface colour"];
            let g = &e.gpu_info;
            self.shown = format!(
                "{:.0} FPS ({:.2} ms, p95 {:.2}) | {}x{} | at {:.1},{:.1},{:.1} m | {} | material: {} | brush r={}{} | rev {} | upload {} B | falling {} (broken off {}){}{} | {}",
                if avg > 0.0 { 1000.0 / avg } else { 0.0 },
                avg,
                p95,
                g.internal_size.0,
                g.internal_size.1,
                p.x,
                p.y,
                p.z,
                if e.player.is_some() { "walking" } else { "flying" },
                mat,
                c.brush,
                if c.cube_brush { " cube" } else { "" },
                e.sim.world.revision,
                g.upload_bytes,
                e.sim.bodies.len(),
                e.sim.counters.detached_clusters,
                modes[e.settings.debug_mode as usize % modes.len()],
                if e.sim.support_on_place { " | K: support on place" } else { "" },
                self.message
            );
        }
        e.status = self.shown.clone();
    }
}

impl Game for Demo {
    fn frame(&mut self, e: &mut Engine, dt: f32) {
        self.frame_times.push(dt * 1000.0);
        self.update_title(e);
    }

    fn key(&mut self, e: &mut Engine, code: KeyCode, pressed: bool) {
        if !pressed {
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
                self.sun_angle += if code == KeyCode::KeyT { -0.08 } else { 0.08 };
                let a = self.sun_angle;
                s.sun_dir = Vec3::new(a.cos() * 0.8, a.sin().max(0.05), 0.35).normalize();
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
            KeyCode::F5 => self.save(e),
            KeyCode::F9 => self.load(e),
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

/// Offline tools: bring the GPU mirror up to date after stepping the
/// simulation by hand and send the changes to `renderer`. Returns the index
/// entries and pool records sent.
fn upload(app: &mut App, renderer: &mut Renderer, device: &wgpu::Device, queue: &wgpu::Queue) -> (usize, usize) {
    app.e.sync_grid();
    let mut n = (0, 0);
    for up in app.e.take_uploads() {
        n.0 += up.index_entries.len();
        n.1 += up.pool_ranges.len();
        renderer.apply_upload(device, queue, app.e.grid(), &up);
    }
    n
}

fn write_bmp(path: &str, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let row = (w * 3 + 3) & !3;
    let size = 54 + row * h;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&[0; 24]);
    for y in (0..h).rev() {
        let start = out.len();
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            out.extend_from_slice(&[rgba[i + 2], rgba[i + 1], rgba[i]]);
        }
        while (out.len() - start) % 4 != 0 {
            out.push(0);
        }
    }
    std::fs::write(path, out)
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

/// Where the ripple window is centred: 8 m in front of the camera, so the
/// window (25.6 m) covers what the camera looks at.
/// Offline tools: one frame of effects (emit from the last tick, move them
/// on the GPU) without drawing.
fn fx_step(app: &mut App, renderer: &mut Renderer, device: &wgpu::Device, queue: &wgpu::Queue) {
    app.e.effects.begin_frame();
    app.e.effects.update(&mut app.e.sim);
    renderer.emit(&app.e.effects.emitters);
    renderer.simulate_effects(device, queue, DT as f32);
}

fn ripple_center(cam: &Camera) -> Vec3 {
    cam.pos + cam.forward() * (80.0 * voxel_core::res() as f32)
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

/// Headless GPU screenshots: `voxel-demo --shot <dir>`.
fn shots(dir: &str, only_far: bool) {
    let _ = std::fs::create_dir_all(dir);
    let out_dir = std::path::PathBuf::from(dir);
    let mut app = App::new();
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(
        instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
    )
    .expect("adapter");
    let info = adapter.get_info();
    println!("adapter: {} | {:?} | {} {}", info.name, info.backend, info.driver, info.driver_info);
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("device");
    let (w, h) = (1280u32, 720u32);
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&device, &queue, fmt, app.e.grid(), (w, h));
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shot"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    let row = (w * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let size = app.demo.params.chunks * 32;
    let mid = size.as_vec3() * 0.5;
    let bridge_z = voxel_core::gen::stream_center_z(&app.demo.params, mid.x);
    // `step`: camera motion per frame (the still ends at `cam`); `taa` off renders one frame
    let take_ex = |app: &mut App, renderer: &mut Renderer, name: &str, cam: Camera, mode: i32, step: Vec3, taa: bool| {
        upload(app, renderer, &device, &queue);
        let poses: Vec<(Vec3, voxel_core::glam::Quat)> = app.e.sim.bodies.iter().map(|b| (b.pos, b.rot)).collect();
        renderer.set_body_poses(&device, &queue, app.e.grid(), &poses);
        app.e.settings.debug_mode = mode;
        // the effects hold still while the still converges
        app.e.settings.dt = 0.0;
        app.e.camera = cam;
        app.e.settings.selected = app.pick().map(|h| (h.cell, h.normal));
        app.e.settings.brush_radius = app.e.controls.brush;
        app.e.settings.hotbar = Some((PLACEABLE.to_vec(), app.e.controls.selected));
        let t = Instant::now();
        // a still: let the temporal anti-aliasing converge on this view
        renderer.reset_history();
        app.e.settings.taa = taa;
        let frames = if taa { 16 } else { 1 };
        for f in 0..frames {
            let mut c = app.e.camera.clone();
            c.pos += step * (f as f32 - (frames - 1) as f32);
            renderer.render(&device, &queue, &view, &c, w as f32 / h as f32, &app.e.settings, f);
        }
        app.e.settings.taa = true;
        app.e.settings.dt = 1.0 / 60.0;
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let ms = t.elapsed().as_secs_f32() * 1000.0;
        let data = buf.slice(..).get_mapped_range().to_vec();
        buf.unmap();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let s = (y * row) as usize;
            rgba.extend_from_slice(&data[s..s + (w * 4) as usize]);
        }
        let path = format!("{dir}/{name}.bmp");
        write_bmp(&path, w, h, &rgba).expect("write bmp");
        println!("{path}: {ms:.1} ms (gpu+readback, cold)");
    };
    let take = |app: &mut App, renderer: &mut Renderer, name: &str, cam: Camera, mode: i32| take_ex(app, renderer, name, cam, mode, Vec3::ZERO, true);
    let r = app.demo.params.res;
    let s = r as f32;
    let overview = Camera::look_at(Vec3::new(-60.0, 330.0, -60.0) * s, Vec3::new(mid.x, 110.0 * s, mid.z), 70.0);
    let bridge = bridge_camera(&app.demo.params);
    let _ = bridge_z;
    take(&mut app, &mut renderer, "01_genel", overview.clone(), 0);
    // the landscape's plants up close (VOX_SHOTS=flora: only these)
    {
        use voxel_core::material::{ids, is_foliage};
        let m = 10.0 * s; // cells per metre

        // close-ups: no brush preview tinting the cells around the crosshair
        let brush = std::mem::replace(&mut app.e.controls.brush, 0);
        // inside the woods: the spot with the most trunks around at chest height
        let best = play::densest_woods(&app);
        if best.0 > 0 {
            let eye = best.1 + Vec3::Y * 1.6 * m;
            take(&mut app, &mut renderer, "15_orman_ici", Camera::look_at(eye, eye + Vec3::new(4.0, -0.5, 2.0) * m, 75.0), 0);
        }
        // the flower meadow and a toadstool: top materials along a spiral from the centre
        let top = |app: &App, x: i32, z: i32| {
            let mut y = app.demo.params.chunks.y * 32 - 1;
            while y > 0 && app.e.sim.world.material(IVec3::new(x, y, z)) == AIR {
                y -= 1;
            }
            (y, app.e.sim.world.material(IVec3::new(x, y, z)))
        };
        let mut flowers = (0, Vec3::ZERO);
        let flora = voxel_core::gen::landscape_flora(&app.demo.params);
        let dry = |t: &&Vec3| {
            let (g, top) = voxel_core::gen::column(&app.demo.params, t.x as i32, t.z as i32);
            let open = [0.3, 0.45, 0.6].iter().all(|&h| app.e.sim.world.material(IVec3::new(t.x as i32, g + (h * m) as i32, t.z as i32)) == AIR);
            top == ids::GRASS && g as f32 > app.demo.params.wl() as f32 + 0.8 * m && open
        };
        let toadstool = flora.toadstools.iter().filter(dry).min_by(|a, b| a.distance(mid).total_cmp(&b.distance(mid))).copied();
        println!("flora: {} shapes, trees oak/pine/birch/cherry/maple/plane/willow = {:?}", flora.len(), flora.trees);
        for k in 0..2500 {
            let a = k as f32 * 2.399_963;
            let d = 0.6 * m * (k as f32).sqrt();
            let (x, z) = ((mid.x + a.cos() * d) as i32, (mid.z + a.sin() * d) as i32);
            // the camera stands 2 m back: keep it inside the world
            let edge = (3.0 * m) as i32;
            let inside = |v: i32, n: i32| v >= edge && v < n * 32 - edge;
            if !inside(x, app.demo.params.chunks.x) || !inside(z, app.demo.params.chunks.z) {
                continue;
            }
            let (y, _) = top(&app, x, z);
            if k % 5 == 0 {
                let mut n = 0;
                for j in 0..25 {
                    let q = (x + (j % 5 - 2) * (0.4 * m) as i32, z + (j / 5 - 2) * (0.4 * m) as i32);
                    let (_, tm) = top(&app, q.0, q.1);
                    n += (is_foliage(tm)
                        && !matches!(
                            tm,
                            ids::LEAVES
                                | ids::LEAVES_PINE
                                | ids::LEAVES_BIRCH
                                | ids::LEAVES_PINK
                                | ids::LEAVES_COPPER
                                | ids::LEAVES_AUTUMN
                                | ids::LEAVES_WILLOW
                        )) as i32;
                }
                if n > flowers.0 {
                    flowers = (n, Vec3::new(x as f32, y as f32, z as f32));
                }
            }
        }
        if flowers.0 > 0 {
            let f = flowers.1;
            // above the ground where the eye stands too (the meadow may lie on a slope)
            let mut eye = f + Vec3::new(-1.6, 0.7, -1.2) * m;
            eye.y = eye.y.max(top(&app, eye.x as i32, eye.z as i32).0 as f32 + 0.5 * m);
            take(&mut app, &mut renderer, "16_cicek_tarlasi", Camera::look_at(eye, f + Vec3::new(1.0, 0.0, 0.8) * m, 65.0), 0);
        }
        // from the side with the least in the way between the camera and the caps
        let view = toadstool.map(|t| {
            let aim = t + Vec3::Y * 0.08 * m;
            let eye_at = |a: f32| aim + Vec3::new(a.cos() * 0.7, 0.3, a.sin() * 0.7) * m;
            let blocked = |a: f32| (3..=10).filter(|&k| app.e.sim.world.material((aim + (eye_at(a) - aim) * (k as f32 / 10.0)).as_ivec3()) != AIR).count();
            let a = (0..8).map(|i| i as f32 * TAU_8).min_by_key(|&a| blocked(a)).unwrap_or(0.0);
            Camera::look_at(eye_at(a), aim, 50.0)
        });
        if let Some(cam) = view {
            take(&mut app, &mut renderer, "17_mantar", cam, 0);
        }
        // an old hollow plane tree at eye height, then from inside its hollow
        // (crouched) out through the doorway; a willow from the creek
        let stand = |app: &App, x: f32, z: f32, eye: f32| {
            let (y, _) = top(app, x as i32, z as i32);
            Vec3::new(x, y as f32 + 1.0 + eye * m, z)
        };
        let nearest = |list: &[(Vec3, f32)]| list.iter().min_by(|a, b| a.0.distance(mid).total_cmp(&b.0.distance(mid))).copied();
        if let Some((base, door)) = nearest(&flora.hollows) {
            let out = Vec3::new(door.cos(), 0.0, door.sin());
            let side = Vec3::new(-out.z, 0.0, out.x);
            let p = base + out * 4.5 * m + side * 1.2 * m;
            let cam = Camera::look_at(stand(&app, p.x, p.z, 1.5), base + Vec3::Y * 1.4 * m, 75.0);
            take(&mut app, &mut renderer, "18_cinar_kovuk", cam, 0);
            let inside = base - out * 0.15 * m + Vec3::Y * 0.95 * m;
            take(&mut app, &mut renderer, "18b_kovugun_ici", Camera::look_at(inside, inside + out * 4.0 * m + Vec3::Y * 0.2 * m, 80.0), 0);
        }
        if let Some((base, water)) = nearest(&flora.willows) {
            let to = Vec3::new(water.cos(), 0.0, water.sin());
            // from out over the creek, looking back at the bank
            let p = base + to * 7.0 * m + Vec3::new(-to.z, 0.0, to.x) * 2.5 * m;
            let eye = Vec3::new(p.x, app.demo.params.wl() as f32 + 1.4 * m, p.z);
            let cam = Camera::look_at(eye, base + Vec3::Y * 1.5 * m, 70.0);
            take(&mut app, &mut renderer, "19_sogut", cam, 0);
        }
        app.e.controls.brush = brush;
        if std::env::var("VOX_SHOTS").is_ok_and(|v| v == "flora") {
            return;
        }
    }
    take(&mut app, &mut renderer, "02_kopru_dere", bridge.clone(), 0);
    // close look down into still, shallow water: colour, ripples, caustics
    let wx = mid.x - 90.0 * s;
    let wz = voxel_core::gen::stream_center_z(&app.demo.params, wx);
    let wl = app.demo.params.wl() as f32;
    let still = Camera::look_at(Vec3::new(wx - 14.0 * s, wl + 14.0 * s, wz - 10.0 * s), Vec3::new(wx + 6.0 * s, wl - 4.0 * s, wz + 2.0 * s), 70.0);
    take(&mut app, &mut renderer, "02b_durgun_su_yakin", still, 0);
    // low across the creek: the banks and trees mirrored in the surface
    let across = Camera::look_at(Vec3::new(wx - 45.0 * s, wl + 6.0 * s, wz - 6.0 * s), Vec3::new(wx + 40.0 * s, wl + 3.0 * s, wz + 4.0 * s), 70.0);
    take(&mut app, &mut renderer, "02k_durgun_su_yansima", across, 0);
    // eye level on a slope, looking across the land at far trees: how distant
    // voxels hold up without TAA, with TAA standing still and walking
    let ex = mid.x - 260.0 * s;
    let ez = mid.z - 240.0 * s;
    let (eh, _) = voxel_core::gen::column(&app.demo.params, ex as i32, ez as i32);
    let far = Camera::look_at(Vec3::new(ex, eh as f32 + 17.0 * s, ez), Vec3::new(mid.x + 100.0 * s, eh as f32 + 5.0 * s, mid.z + 200.0 * s), 70.0);
    let walk = (far.forward() * Vec3::new(1.0, 0.0, 1.0)).normalize_or_zero() * (1.4 / 60.0 / voxel_core::voxel_size_m());
    take_ex(&mut app, &mut renderer, "02c_uzak_taa_kapali", far.clone(), 0, Vec3::ZERO, false);
    take_ex(&mut app, &mut renderer, "02d_uzak_taa_durgun", far.clone(), 0, Vec3::ZERO, true);
    take_ex(&mut app, &mut renderer, "02e_uzak_taa_yururken", far.clone(), 0, walk, true);
    // the same without the distant pre-filter
    app.e.settings.far_filter = false;
    take_ex(&mut app, &mut renderer, "02f_uzak_filtresiz_taa_kapali", far.clone(), 0, Vec3::ZERO, false);
    take_ex(&mut app, &mut renderer, "02g_uzak_filtresiz_yururken", far.clone(), 0, walk, true);
    app.e.settings.far_filter = true;
    // temporal upscaling: trace fewer pixels, resolve at the output size
    for (scale, tag) in [(0.67f32, "067"), (0.5, "050")] {
        renderer.render_scale = scale;
        renderer.resize(&device, (w, h));
        take_ex(&mut app, &mut renderer, &format!("02h_uzak_olcek{tag}_durgun"), far.clone(), 0, Vec3::ZERO, true);
        take_ex(&mut app, &mut renderer, &format!("02i_uzak_olcek{tag}_yururken"), far.clone(), 0, walk, true);
        take_ex(&mut app, &mut renderer, &format!("02j_kopru_olcek{tag}"), bridge.clone(), 0, Vec3::ZERO, true);
    }
    renderer.render_scale = 1.0;
    renderer.resize(&device, (w, h));
    if only_far {
        return;
    }
    take(&mut app, &mut renderer, "03_adim_isi_haritasi", overview.clone(), 1);
    // dig a crater + build a small tower in front of the bridge camera, then re-render
    let gx = mid.x as i32 - 150 * r;
    let gz = bridge_z as i32 + 110 * r;
    let (gh, _) = voxel_core::gen::column(&app.demo.params, gx, gz);
    let target = Vec3::new(gx as f32, gh as f32, gz as f32);
    let look = Camera::look_at(target + Vec3::new(-48.0, 42.0, 40.0) * s, target + Vec3::new(8.0, 0.0, 0.0) * s, 70.0);
    // explicit, replayable edits: a crater, a brick tower and a glow stone
    let c = target.as_ivec3();
    let edits = [
        (EditShape::Sphere { center: c, radius: 16.5 * s }, AIR),
        (EditShape::Box { min: c + IVec3::new(24, -6, -4) * r, max: c + IVec3::new(32, 46, 4) * r }, voxel_core::material::ids::BRICK),
        (EditShape::Sphere { center: c + IVec3::new(-4, -10, 0) * r, radius: 3.5 * s }, voxel_core::material::ids::GLOW),
    ];
    for (shape, material) in edits {
        let op_id = app.e.next_op();
        app.e.sim.submit(Command::Edit { op_id, shape, material });
    }
    app.e.sim.step();
    fx_step(&mut app, &mut renderer, &device, &queue);
    let (entries, records) = upload(&mut app, &mut renderer, &device, &queue);
    println!(
        "edits: {} cells changed, upload {} B (index {entries} + pool records {records}), pool reallocs {}",
        app.e.sim.counters.cells_changed, renderer.uploads.last_bytes, renderer.uploads.pool_reallocs
    );
    app.e.controls.brush = 0;
    take(&mut app, &mut renderer, "04_kazi_ve_kule", look, 0);
    println!("sim: rev {} applied {} cells {}", app.e.sim.world.revision, app.e.sim.counters.commands_applied, app.e.sim.counters.cells_changed);

    // Acceptance-scene first half: cut the footbridge's last supports.
    let x0 = (app.demo.params.chunks.x * 32) / 2 - 6 * r;
    let x1 = x0 + 12 * r;
    let zc = voxel_core::gen::stream_center_z(&app.demo.params, (x0 + x1) as f32 * 0.5).round() as i32;
    let (wl, deck) = (app.demo.params.wl(), app.demo.params.wl() + 14 * r);
    // the deck ends where the banks rise (generator v2): follow its planks
    // out from the middle and cut 30 cm in from each end
    let deck_end = |dir: i32| {
        let mut z = zc;
        while app.e.sim.world.material(IVec3::new((x0 + x1) / 2, deck, z + dir)) == voxel_core::material::ids::PLANKS {
            z += dir;
        }
        z
    };
    let (za, zb) = (deck_end(-1) + 3 * r, deck_end(1) - 3 * r);
    let cuts = [
        EditShape::Box { min: IVec3::new(x0 - r, deck - 2 * r, za), max: IVec3::new(x1 + r, deck + 12 * r, za + 3 * r) },
        EditShape::Box { min: IVec3::new(x0 - r, deck - 2 * r, zb - 3 * r), max: IVec3::new(x1 + r, deck + 12 * r, zb) },
        EditShape::Box { min: IVec3::new(x0, wl - 30 * r, zc - 21 * r), max: IVec3::new(x1, deck - 3 * r, zc - 18 * r) },
        EditShape::Box { min: IVec3::new(x0, wl - 30 * r, zc + 19 * r), max: IVec3::new(x1, deck - 3 * r, zc + 22 * r) },
    ];
    for shape in cuts {
        let op_id = app.e.next_op();
        app.e.sim.submit(Command::Edit { op_id, shape, material: AIR });
    }
    let t = Instant::now();
    app.e.sim.step();
    fx_step(&mut app, &mut renderer, &device, &queue);
    println!(
        "bridge cut: detached clusters {} ({} cells), support search {:.1} ms",
        app.e.sim.counters.detached_clusters,
        app.e.sim.counters.detached_cells,
        t.elapsed().as_secs_f32() * 1000.0
    );
    // the deck is a large part: its support search runs over several ticks
    // (fixed work per tick) before it breaks off whole
    let mut waited = 0;
    while app.e.sim.counters.detached_clusters == 0 && waited < 600 {
        app.e.sim.step();
        fx_step(&mut app, &mut renderer, &device, &queue);
        waited += 1;
    }
    println!(
        "bridge deck broke off after {waited} more ticks: {} clusters ({} cells), {} bodies",
        app.e.sim.counters.detached_clusters,
        app.e.sim.counters.detached_cells,
        app.e.sim.bodies.len()
    );
    // water balance: integer units, total = initial + sources − sinks at every tick
    let water_before = app.e.sim.water.held();
    for _ in 0..12 {
        app.e.sim.step();
        fx_step(&mut app, &mut renderer, &device, &queue);
    }
    upload(&mut app, &mut renderer, &device, &queue);
    let bcam = bridge_camera(&app.demo.params);
    take(&mut app, &mut renderer, "05_kopru_kesildi_dusuyor", bcam.clone(), 0);
    let mut n = 0;
    let mut splash_at = None;
    while app.e.sim.bodies.iter().any(|b| !b.sleeping) && n < 1200 {
        app.e.sim.step();
        fx_step(&mut app, &mut renderer, &device, &queue);
        renderer.update_ripples(&device, &queue, ripple_center(&bcam), DT as f32, &app.e.effects.impacts);
        if splash_at.is_none() && app.e.effects.impacts.iter().any(|i| i[3] > 0.1) {
            splash_at = Some(n);
        }
        if splash_at.is_some_and(|s| n == s + 45) {
            // 0.75 s after the deck hits the water: spray in the air, rings on the surface
            upload(&mut app, &mut renderer, &device, &queue);
            let rf = app.demo.params.res as f32;
            let bz = voxel_core::gen::stream_center_z(&app.demo.params, mid.x);
            let at = Vec3::new(mid.x, app.demo.params.wl() as f32, bz);
            // over the stream, 6 m upstream of the bridge
            let ex = mid.x - 60.0 * rf;
            let eye = Vec3::new(ex, app.demo.params.wl() as f32 + 26.0 * rf, voxel_core::gen::stream_center_z(&app.demo.params, ex));
            let near = Camera::look_at(eye, at, 70.0);
            take(&mut app, &mut renderer, "05b_kopru_suya_carpti", near, 0);
        }
        n += 1;
    }
    upload(&mut app, &mut renderer, &device, &queue);
    take(&mut app, &mut renderer, "06_kopru_dereye_dustu", bcam, 0);
    let w = &mut app.e.sim.water;
    let water_after = w.held();
    let balanced = w.balanced() && w.audit(&app.e.sim.world) == (w.total, 0);
    println!(
        "bodies: {} ({} asleep) after {} more ticks; rapier step max {} us, terrain mirror max {} us, {} bricks / {} voxels mirrored; water units before {} after {} (balanced: {}, peak active {} cells, step max {} us)",
        app.e.sim.bodies.len(),
        app.e.sim.bodies.iter().filter(|b| b.sleeping).count(),
        n,
        app.e.sim.rigid.stats.max_step_us,
        app.e.sim.rigid.stats.max_mirror_us,
        app.e.sim.rigid.stats.bricks_mirrored,
        app.e.sim.rigid.stats.terrain_voxels,
        water_before,
        water_after,
        balanced,
        w.stats.active_max,
        w.stats.step_us_max
    );
    for b in &app.e.sim.bodies {
        let (lo, hi) = b.world_aabb();
        println!(
            "  body {}: {} cells, {:.0} kg, aabb y {:.1}..{:.1}, tilt {:.1} deg",
            b.id,
            b.solid,
            b.mass.mass_kg,
            lo.y,
            hi.y,
            (b.rot * Vec3::Y).angle_between(Vec3::Y).to_degrees()
        );
    }
    // P09: the floating deck seen from under the water
    if let Some(deck) = app.e.sim.bodies.iter().min_by_key(|b| b.solid) {
        let (lo, hi) = deck.world_aabb();
        let c = (lo + hi) * 0.5;
        let p = &app.demo.params;
        let s = p.res as f32;
        let cx = c.x - 26.0 * s;
        let eye = Vec3::new(cx, p.wl() as f32 - 5.0 * s, voxel_core::gen::stream_center_z(p, cx));
        let in_water = app.e.sim.world.material(eye.floor().as_ivec3()) == voxel_core::material::ids::WATER;
        let f = app.e.sim.water_forces.get(app.e.sim.bodies.iter().position(|b| b.id == deck.id).unwrap_or(0)).copied().unwrap_or_default();
        println!(
            "deck: {:.0} % submerged, camera in water: {in_water}; buoyancy sampling max {} us, mean {} us",
            f.fraction * 100.0,
            app.e.sim.rigid.stats.max_water_us,
            app.e.sim.rigid.stats.sum_water_us / app.e.sim.rigid.stats.water_calls.max(1)
        );
        let cam = Camera::look_at(eye, Vec3::new(c.x, p.wl() as f32, c.z), 75.0);
        take(&mut app, &mut renderer, "06b_tahta_su_altindan", cam, 0);
    }

    // Walking: drop a player on the bank and walk 4 s downhill towards the water.
    let rf = r as f32;
    let vm = voxel_core::voxel_size_m();
    let sx = mid.x as i32 - 200 * r;
    let sz = bridge_z as i32 - 120 * r;
    let (sh, _) = voxel_core::gen::column(&app.demo.params, sx, sz);
    let mut pl = Player::new(Vec3::new(sx as f32 + 0.5, sh as f32 + 30.0 * rf, sz as f32 + 0.5));
    let dir = Vec3::new(0.5, 0.0, 1.0).normalize();
    let start = pl.pos;
    let mut max_y_drop = 0.0f32;
    for _ in 0..240 {
        let y0 = pl.pos.y;
        pl.step(&app.e.sim.world, dir * 40.0 * rf, false, 1.0 / 60.0);
        max_y_drop = max_y_drop.max(y0 - pl.pos.y);
    }
    let inside = pl.collides_at(&app.e.sim.world, pl.pos);
    println!(
        "walk: {:.1} m horizontal, on_ground {}, inside solid {}, from y {:.1} to {:.1} m",
        (Vec3::new(pl.pos.x, 0.0, pl.pos.z) - Vec3::new(start.x, 0.0, start.z)).length() * vm,
        pl.on_ground,
        inside,
        start.y * vm,
        pl.pos.y * vm
    );
    let eye = pl.eye();
    take(&mut app, &mut renderer, "07_yurume_goz_hizasi", Camera::look_at(eye, eye + (dir * 100.0 - Vec3::Y * 12.0) * rf, 75.0), 0);

    // Rigid bodies (P06): an L-shaped brick block and a spinning plank slab dropped on a slope.
    use voxel_core::body::VoxelBody;
    use voxel_core::glam::Quat;
    use voxel_core::material::ids;
    let (px, pz) = (sx + 60 * r, sz + 40 * r);
    // body shapes are laid out in 10 cm blocks of r³ cells
    let expand = |cells: Vec<(IVec3, u16)>| -> Vec<(IVec3, u16)> {
        cells.into_iter().flat_map(|(c, m)| (0..r * r * r).map(move |i| (c * r + IVec3::new(i % r, (i / r) % r, i / (r * r)), m))).collect()
    };
    let (gh, _) = voxel_core::gen::column(&app.demo.params, px, pz);
    let mut l_cells = vec![];
    for z in 0..5 {
        for y in 0..18 {
            for x in 0..20 {
                if y < 5 || x < 5 {
                    l_cells.push((IVec3::new(x, y, z), if (x + y) % 9 == 0 { ids::GLOW } else { ids::BRICK }));
                }
            }
        }
    }
    let l_block = VoxelBody::from_local(
        0,
        IVec3::new(20, 18, 5) * r,
        &expand(l_cells),
        Vec3::new(px as f32, gh as f32 + 45.0 * rf, pz as f32),
        Quat::from_euler(voxel_core::glam::EulerRot::XYZ, 0.3, 0.6, 0.2),
    );
    let slab_cells: Vec<_> = (0..24 * 2 * 14).map(|i| (IVec3::new(i % 24, (i / 24) % 2, i / 48), ids::PLANKS)).collect();
    let mut slab = VoxelBody::from_local(
        0,
        IVec3::new(24, 2, 14) * r,
        &expand(slab_cells),
        Vec3::new(px as f32 + 30.0 * rf, gh as f32 + 60.0 * rf, pz as f32 + 10.0 * rf),
        Quat::from_rotation_z(0.5),
    );
    slab.angvel = Vec3::new(1.5, 0.5, 4.0);
    app.e.sim.spawn_body(l_block);
    app.e.sim.spawn_body(slab);
    for _ in 0..42 {
        app.e.sim.step();
        fx_step(&mut app, &mut renderer, &device, &queue);
    }
    upload(&mut app, &mut renderer, &device, &queue);
    let drop = Vec3::new(px as f32, gh as f32, pz as f32);
    let bcam = Camera::look_at(drop + Vec3::new(50.0, 33.0, 21.0) * rf, drop + Vec3::new(-10.0, 6.0, 6.0) * rf, 60.0);
    take(&mut app, &mut renderer, "08_govdeler_donerek_dusuyor", bcam.clone(), 0);
    let mut n = 0;
    while app.e.sim.bodies.iter().any(|b| !b.sleeping) && n < 900 {
        app.e.sim.step();
        fx_step(&mut app, &mut renderer, &device, &queue);
        n += 1;
    }
    upload(&mut app, &mut renderer, &device, &queue);
    take(&mut app, &mut renderer, "09_govdeler_yamacta_durdu", bcam, 0);
    let tilts: Vec<String> =
        app.e.sim.bodies.iter().rev().take(2).map(|b| format!("{:.0} deg", (b.rot * Vec3::Y).angle_between(Vec3::Y).to_degrees())).collect();
    println!(
        "tumbling bodies at rest after {} ticks (all asleep: {}), tilts {:?}, rapier step max {} us",
        n,
        app.e.sim.bodies.iter().all(|b| b.sleeping),
        tilts,
        app.e.sim.rigid.stats.max_step_us
    );
    println!(
        "sim: worst tick {} us (edit {} / support {} / water {} / rigid {})",
        app.e.sim.counters.max_tick_us,
        app.e.sim.counters.max_edit_us,
        app.e.sim.counters.max_support_us,
        app.e.sim.counters.max_water_us,
        app.e.sim.counters.max_rigid_us
    );
    // P05: checkpoint of the end state (crater, tower, cut bridge, bodies, water)
    let t = Instant::now();
    let bytes = voxel_core::save::write_checkpoint(&app.e.sim, &app.demo.params);
    let write_ms = t.elapsed().as_secs_f64() * 1e3;
    let path = out_dir.join("checkpoint.vxs");
    let t = Instant::now();
    voxel_core::save::write_atomic(&path, &bytes).expect("checkpoint write");
    let disk_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (back, info) = voxel_core::save::read_checkpoint(&std::fs::read(&path).unwrap()).expect("checkpoint read");
    let read_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "checkpoint: {:.2} MiB, {} changed chunks of {}, {} bodies | encode {:.0} ms, disk {:.0} ms, load (regenerate + apply) {:.0} ms | digest equal: {}",
        bytes.len() as f64 / (1 << 20) as f64,
        info.changed_chunks,
        app.e.sim.world.chunk_coords().count(),
        info.bodies,
        write_ms,
        disk_ms,
        read_ms,
        back.digest() == app.e.sim.digest()
    );
    // Effects up close: a meadow at shin height (grass blades in the wind),
    // and a block dropped into the stream (spray, foam, bubbles under water)
    {
        let rf = r as f32;
        let height = app.demo.params.chunks.y * 32;
        let top = |app: &App, x: i32, z: i32| -> (i32, u16) {
            let mut y = height - 1;
            while y > 0 && app.e.sim.world.material(IVec3::new(x, y, z)) == AIR {
                y -= 1;
            }
            (y, app.e.sim.world.material(IVec3::new(x, y, z)))
        };
        // an open patch of grass: grass on top at the centre and around it
        let mut meadow = None;
        'find: for k in 0..200 {
            let a = k as f32 * 2.399_963;
            let d = 30.0 * rf * (k as f32).sqrt();
            let (x, z) = ((mid.x + a.cos() * d) as i32, (mid.z + a.sin() * d) as i32);
            let (y, m) = top(&app, x, z);
            if m != ids::GRASS {
                continue;
            }
            for (dx, dz) in [(-40, 0), (40, 0), (0, -40), (0, 40), (60, 20), (30, -30)] {
                let (yy, mm) = top(&app, x + dx * r, z + dz * r);
                if mm != ids::GRASS || (yy - y).abs() > 15 * r {
                    continue 'find;
                }
            }
            meadow = Some(IVec3::new(x, y + 1, z));
            break;
        }
        if let Some(g) = meadow {
            let gv = g.as_vec3();
            let cam = Camera::look_at(gv + Vec3::new(0.0, 3.5 * rf, 0.0), gv + Vec3::new(40.0 * rf, 0.0, 15.0 * rf), 70.0);
            app.e.settings.time = 2.0;
            take(&mut app, &mut renderer, "13_cimen_yakin", cam.clone(), 0);
            app.e.settings.time = 2.7;
            take(&mut app, &mut renderer, "13b_cimen_ruzgarda", cam, 0);
            // a path walked across the meadow (the newest step bends the
            // most) and a 40 cm crate-sized body lying in the grass
            // each on the ground where it stands
            let ground = |app: &App, p: Vec3| {
                let (yy, _) = top(app, p.x as i32, p.z as i32);
                Vec3::new(p.x, (yy + 1) as f32, p.z)
            };
            let mut push: Vec<Vec4> = (0..10)
                .map(|i| {
                    let f = i as f32 / 9.0;
                    ground(&app, gv + Vec3::new((10.0 + 26.0 * f) * rf, 0.0, (-12.0 + 22.0 * f) * rf)).extend(4.0 * rf * (0.4 + 0.6 * f))
                })
                .collect();
            push.push(ground(&app, gv + Vec3::new(22.0 * rf, 0.0, 14.0 * rf)).extend(2.4 * rf));
            renderer.set_grass_pushers(&push);
            let above = Camera::look_at(gv + Vec3::new(4.0 * rf, 22.0 * rf, -8.0 * rf), gv + Vec3::new(24.0 * rf, 0.0, 2.0 * rf), 70.0);
            take(&mut app, &mut renderer, "13c_cimen_ezilmis", above, 0);
            renderer.set_grass_pushers(&[]);
            app.e.settings.time = 0.0;
        } else {
            println!("no open meadow found for the grass still");
        }
        // a 30 cm plank block dropped into the stream, 6 m upstream of the bridge
        let sx = mid.x - 60.0 * rf;
        let sz = voxel_core::gen::stream_center_z(&app.demo.params, sx);
        let at = Vec3::new(sx, app.demo.params.wl() as f32, sz);
        let n3 = 3 * r;
        let cells: Vec<(IVec3, u16)> = (0..n3 * n3 * n3).map(|i| (IVec3::new(i % n3, (i / n3) % n3, i / (n3 * n3)), ids::PLANKS)).collect();
        app.e.sim.spawn_body(VoxelBody::from_local(0, IVec3::splat(n3), &cells, at + Vec3::new(0.0, 30.0 * rf, 0.0), Quat::from_rotation_y(0.4)));
        let mut hit = None;
        for n in 0..400 {
            app.e.sim.step();
            fx_step(&mut app, &mut renderer, &device, &queue);
            renderer.update_ripples(&device, &queue, at, DT as f32, &app.e.effects.impacts);
            if hit.is_none() && app.e.effects.impacts.iter().any(|i| i[3] > 0.05) {
                hit = Some(n);
            }
            if hit.is_some_and(|h| n >= h + 12) {
                break;
            }
        }
        upload(&mut app, &mut renderer, &device, &queue);
        let side = Camera::look_at(at + Vec3::new(-28.0 * rf, 14.0 * rf, -22.0 * rf), at + Vec3::new(0.0, 2.0 * rf, 0.0), 60.0);
        take(&mut app, &mut renderer, "14_suya_dusen_blok", side, 0);
        for _ in 0..30 {
            app.e.sim.step();
            fx_step(&mut app, &mut renderer, &device, &queue);
            renderer.update_ripples(&device, &queue, at, DT as f32, &app.e.effects.impacts);
        }
        let down = Camera::look_at(at + Vec3::new(-7.0 * rf, 16.0 * rf, -5.0 * rf), at + Vec3::new(0.0, -4.0 * rf, 0.0), 60.0);
        take(&mut app, &mut renderer, "14b_baloncuklar", down, 0);
        println!("splash: hit after {} ticks, {} particles requested so far", hit.map_or(-1, |h| h), app.e.effects.stats.emitted);
    }
    // the demo's own F5 / F9 path (saves/quick.vxs)
    let before = app.e.sim.digest();
    app.demo.save(&mut app.e);
    app.demo.load(&mut app.e);
    // F9 updated only the chunks that did not come from the running world:
    // the GPU grid must still show the loaded world everywhere
    let size = app.e.grid().size_cells();
    let mut rng = voxel_core::rng::Rng::new(9);
    let bad = (0..300_000)
        .filter(|_| {
            let c = IVec3::new((rng.next_u32() % size.x as u32) as i32, (rng.next_u32() % size.y as u32) as i32, (rng.next_u32() % size.z as u32) as i32);
            app.e.grid().material_local(c) != app.e.sim.world.material(c)
        })
        .count();
    println!("F5/F9: {} | digest equal: {} | GPU grid cells differing from the world: {bad} of 300000", app.e.status, app.e.sim.digest() == before);
    // P12 acceptance scene: dam opens, post is cut, the plank drifts to the basin
    use voxel_core::scenario::{acceptance_commands, water_in, CUT_TICK};
    let mut acc = App::with_params(GenParams::acceptance(r));
    for c in acceptance_commands(r) {
        acc.e.sim.submit_timed(c);
    }
    renderer = Renderer::new(&device, &queue, fmt, acc.e.grid(), (1280, 720));
    let cam = acceptance_camera(r);
    take(&mut acc, &mut renderer, "10_kabul_baslangic", cam.clone(), 0);
    let layout = voxel_core::gen::AcceptanceLayout::at_res(r);
    let t = Instant::now();
    while acc.e.sim.tick <= CUT_TICK {
        acc.e.sim.step();
        fx_step(&mut acc, &mut renderer, &device, &queue);
        renderer.update_ripples(&device, &queue, ripple_center(&cam), DT as f32, &acc.e.effects.impacts);
    }
    let x0 = acc.e.sim.bodies.first().map(|b| b.com_world().x).unwrap_or(0.0);
    while acc.e.sim.tick < CUT_TICK + 480 {
        acc.e.sim.step();
        fx_step(&mut acc, &mut renderer, &device, &queue);
        renderer.update_ripples(&device, &queue, ripple_center(&cam), DT as f32, &acc.e.effects.impacts);
    }
    let sim_s = t.elapsed().as_secs_f32();
    upload(&mut acc, &mut renderer, &device, &queue);
    take(&mut acc, &mut renderer, "11_kabul_tahta_akintida", cam, 0);
    // close to where the channel pours into the basin: spray and foam
    let ar = acc.demo.params.res as f32;
    let fall = Camera::look_at(Vec3::new(118.0, 44.0, 16.0) * ar, Vec3::new(100.0, 14.0, 32.0) * ar, 70.0);
    take(&mut acc, &mut renderer, "12_kabul_selale", fall, 0);
    let sp = &acc.e.effects.stats;
    println!("effects: {} particles requested, CPU update max {} us", sp.emitted, sp.update_us_max);
    println!(
        "acceptance: {} bodies, plank drifted {:+.2} m in 8 s, basin {} units, water {} = {} | {} ticks in {sim_s:.1} s, worst tick {} us",
        acc.e.sim.bodies.len(),
        acc.e.sim.bodies.first().map(|b| (b.com_world().x - x0) * voxel_core::body::cell_m()).unwrap_or(0.0),
        water_in(&acc.e.sim, layout.basin),
        acc.e.sim.water.total,
        acc.e.sim.water.initial,
        acc.e.sim.tick,
        acc.e.sim.counters.max_tick_us
    );
}

/// Fixed camera path benchmark at 1920x1080 (P11 seed): `voxel-demo --bench`.
fn bench() {
    let mut app = App::new();
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(
        instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
    )
    .expect("adapter");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            required_limits: adapter.limits(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("device");
    let (w, h) = (1920u32, 1080u32);
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&device, &queue, fmt, app.e.grid(), (w, h));
    if let Some(p) = &app.demo.looks_path {
        if let Err(e) = renderer.set_looks(&device, &queue, &std::fs::read_to_string(p).unwrap_or_default()) {
            println!("recipes: {}:{e} (the built-in ones stay)", p.display());
        }
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    let mid = (app.demo.params.chunks * 32).as_vec3() * 0.5;
    let mut settings = FrameSettings::default();
    println!("bench: {} ({:?}, {} {}), {}x{}", info.name, info.backend, info.driver, info.driver_info, w, h);
    let _ = std::fs::create_dir_all("bench");
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let csv_path = format!("bench/bench_{stamp}.csv");
    let mut csv = format!(
        "# gpu={} backend={:?} driver={} {} res={}x{} cpus={} os={} seed={} gen=v{} voxel_cm={} vres={} source={}
profile,frame,ms,gpu_trace_ms,gpu_particles_ms,gpu_taa_ms,gpu_blit_ms
",
        info.name,
        info.backend,
        info.driver,
        info.driver_info,
        w,
        h,
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        std::env::consts::OS,
        app.demo.params.seed,
        voxel_core::gen::GENERATOR_VERSION,
        voxel_core::voxel_size_m() * 100.0,
        app.demo.params.res,
        source_id()
    );
    println!("source: {} | voxel {} cm", source_id(), voxel_core::voxel_size_m() * 100.0);
    // looking down into the stream: the water-shading worst case
    let wx = mid.x - 90.0 * app.demo.params.res as f32;
    let wz = voxel_core::gen::stream_center_z(&app.demo.params, wx);
    let wl = app.demo.params.wl() as f32;
    for (label, scale, shadows, ao, bodies, water, parts, taa, far) in [
        ("full quality", 1.0f32, true, true, 0usize, false, false, true, true),
        ("far filter off", 1.0, true, true, 0, false, false, true, false),
        ("TAA off", 1.0, true, true, 0, false, false, false, true),
        ("no shadows", 1.0, false, true, 0, false, false, true, true),
        ("0.67 scale", 0.67, true, true, 0, false, false, true, true),
        ("0.5 scale", 0.5, true, true, 0, false, false, true, true),
        ("near water", 1.0, true, true, 0, true, false, true, true),
        ("grass off", 1.0, true, true, 0, false, false, true, true),
        ("recipes off", 1.0, true, true, 0, false, false, true, true),
        ("64k particles", 1.0, true, true, 0, false, true, true, true),
        ("16 bodies", 1.0, true, true, 16, false, false, true, true),
        ("64 bodies", 1.0, true, true, 64, false, false, true, true),
        ("256 bodies", 1.0, true, true, 256, false, false, true, true),
        ("256 bodies brick", 1.0, true, true, 256, false, false, true, true),
        ("256 bodies flat", 1.0, true, true, 256, false, false, true, true),
    ] {
        // VOX_BENCH_ROWS="near water,full" runs only the rows whose label contains one of them
        if let Ok(rows) = std::env::var("VOX_BENCH_ROWS") {
            if !rows.split(',').any(|r| label.contains(r.trim())) {
                continue;
            }
        }
        // the body rows again with each storage form forced (the plain row picks per body)
        app.e.grid_mut().body_format = match label {
            "256 bodies brick" => voxel_core::raycast::BodyFormat::Bricks,
            "256 bodies flat" => voxel_core::raycast::BodyFormat::Flat,
            _ => voxel_core::raycast::BodyFormat::Auto,
        };
        settings.taa = taa;
        settings.far_filter = far;
        settings.grass = label != "grass off";
        renderer.set_looks_enabled(&queue, label != "recipes off");
        // 64k motes in a 20 m box over the centre of the view, emitted over
        // the first warm-up frames (a frame starts at most MAX_NEW_PER_FRAME)
        renderer.effects.clear(&queue);
        let cloud = Emitter {
            pos: Vec3::new(mid.x, 110.0 * app.demo.params.res as f32, mid.z),
            spread: Vec3::splat(100.0 * app.demo.params.res as f32),
            vel: Vec3::ZERO,
            jitter: 0.0,
            ring: 0.0,
            up: 0.0,
            count: voxel_core::effects::MAX_NEW_PER_FRAME,
            kind: Kind::Mote,
            size: 1,
            material: 0,
            life: (1000.0, 1000.0),
        };
        if bodies > 0 {
            // rotated 80 cm blocks (mixed materials, hollow centre) spread
            // over a disc under the orbiting camera: some in view, some behind
            // it, some only casting shadows into it
            use voxel_core::glam::Quat;
            use voxel_core::material::ids;
            let mut cells = vec![];
            let r = app.demo.params.res;
            let n = 8 * r;
            for z in 0..n {
                for y in 0..n {
                    for x in 0..n {
                        let inner = (r..n - r).contains(&x) && (r..n - r).contains(&y) && (r..n - r).contains(&z);
                        if !inner || (x / r + y / r + z / r) % 5 == 0 {
                            cells.push((
                                IVec3::new(x, y, z),
                                [ids::BRICK, ids::PLANKS, ids::STONE, ids::GLOW][((x / (4 * r) + y / (4 * r) + z / (4 * r)) % 4) as usize],
                            ));
                        }
                    }
                }
            }
            app.e.sim.bodies.clear();
            for k in 0..bodies {
                // golden-angle spiral: even spread for any count
                let a = k as f32 * 2.399_963;
                let d = 160.0 * ((k as f32 + 0.5) / bodies as f32).sqrt();
                let s = r as f32;
                let pos = Vec3::new(mid.x + a.cos() * d * s, (145.0 + (k % 4) as f32 * 10.0) * s, mid.z + a.sin() * d * s);
                let rot = Quat::from_euler(voxel_core::glam::EulerRot::XYZ, a, a * 0.7, a * 1.3);
                app.e.sim.spawn_body(voxel_core::body::VoxelBody::from_local(0, IVec3::splat(n), &cells, pos, rot));
            }
            upload(&mut app, &mut renderer, &device, &queue);
            let poses: Vec<(Vec3, Quat)> = app.e.sim.bodies.iter().map(|b| (b.pos, b.rot)).collect();
            renderer.set_body_poses(&device, &queue, app.e.grid(), &poses);
        }
        renderer.render_scale = scale;
        renderer.resize(&device, (w, h));
        settings.shadows = shadows;
        settings.ao = ao;
        let mut times = vec![];
        let mut gpu: Vec<voxel_render::PassTimes> = vec![];
        for f in 0..(15 + 240) {
            let a = f as f32 / 240.0 * std::f32::consts::TAU;
            let s = app.demo.params.res as f32;
            let pos = mid + Vec3::new(a.cos() * 260.0, 120.0 + (a * 2.0).sin() * 40.0, a.sin() * 260.0) * s;
            let cam = if water {
                let c = Vec3::new(wx + a.cos() * 6.0 * s, wl, wz + a.sin() * 3.0 * s);
                Camera::look_at(c + Vec3::new(-14.0, 14.0, -10.0) * s, c + Vec3::new(6.0, -4.0, 2.0) * s, 70.0)
            } else {
                Camera::look_at(pos, Vec3::new(mid.x, 110.0 * s, mid.z), 70.0)
            };
            if parts && f < 4 {
                renderer.emit(&[cloud]);
            }
            let t = Instant::now();
            // the live demo steps the ripples every frame: include them
            renderer.update_ripples(&device, &queue, ripple_center(&cam), 1.0 / 60.0, &[]);
            renderer.render(&device, &queue, &view, &cam, w as f32 / h as f32, &settings, f);
            device.poll(wgpu::Maintain::Wait);
            if f >= 15 {
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let g = renderer.pass_times(&device).unwrap_or_default();
                csv.push_str(&format!("{label},{},{ms:.4},{:.4},{:.4},{:.4},{:.4}\n", f - 15, g.trace, g.particles, g.taa, g.blit));
                times.push(ms);
                gpu.push(g);
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = times.iter().sum::<f64>() / times.len() as f64;
        let gavg = |f: fn(&voxel_render::PassTimes) -> f64| gpu.iter().map(f).sum::<f64>() / gpu.len().max(1) as f64;
        let gpu_line = if gpu.iter().any(|g| g.total() > 0.0) {
            format!(" | GPU trace {:.2} particles {:.2} TAA {:.2} blit {:.2} ms", gavg(|g| g.trace), gavg(|g| g.particles), gavg(|g| g.taa), gavg(|g| g.blit))
        } else {
            String::new()
        };
        let pct = |p: f64| times[((times.len() as f64 - 1.0) * p) as usize];
        println!(
            "  {label:>10}: avg {avg:.2} ms ({:.0} FPS) | p95 {:.2} | p99 {:.2} | internal {}x{}{gpu_line}",
            1000.0 / avg,
            pct(0.95),
            pct(0.99),
            renderer.internal_size.0,
            renderer.internal_size.1
        );
    }
    match std::fs::write(&csv_path, csv) {
        Ok(_) => println!("raw frame times: {csv_path}"),
        Err(e) => eprintln!("cannot write the csv: {e}"),
    }
}

/// Source revision for bench records: short commit, plus the number of
/// changed tracked files when the tree is dirty ("?" outside a git checkout).
fn source_id() -> String {
    let git = |args: &[&str]| {
        std::process::Command::new("git").args(args).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    match git(&["rev-parse", "--short=12", "HEAD"]) {
        Some(rev) => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).map_or(0, |s| s.lines().count());
            if dirty > 0 {
                format!("{rev}+{dirty}-modified")
            } else {
                rev
            }
        }
        None => "?".into(),
    }
}

/// Demo voxel size: 4 cells per 10 cm = 2.5 cm.
const DEFAULT_RES: i32 = 4;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // --res N: cells per 10 cm (1 = 10 cm, 2 = 5 cm, 4 = 2.5 cm); default 2.5 cm
    let r = args.iter().position(|a| a == "--res").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_RES);
    voxel_core::set_res(r);
    if args.iter().any(|a| a == "--bench") {
        bench();
        return;
    }
    if args.iter().any(|a| a == "--play") {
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
    let mut app = if acceptance {
        App::with_params(GenParams::acceptance(r))
    } else if trees {
        App::with_params(GenParams::specimens(r, false))
    } else if forest {
        App::with_params(GenParams::forest(r))
    } else {
        App::new()
    };
    // --looks FILE: appearance recipes to use and watch (default assets/looks.txt)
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
    if acceptance && !args.iter().any(|a| a == "--free") {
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
    app.e.walk_from_camera();
    let config = Config {
        title: "PapinVox v0.1".into(),
        res: r,
        render_scale,
        show_fps: false,
        looks: app.demo.looks_path.clone(),
        watch_looks: true,
        ..Config::default()
    };
    if let Err(e) = voxel_app::run_engine(config, app.e, app.demo) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// The forest scene offscreen (`--shot <dir> --scene forest`): stills with
/// the appearance recipes on and off, the debug views, close-ups of a
/// canopy, the path cut open and the flowers moving, a cut tree top falling
/// and the same after save and load, and GPU times of the reference view at
/// 1920 × 1080 with and without the recipes.
/// Offscreen 1920 × 1080 stills with the GPU time of the trace pass (as the
/// play route renders), for the `--scene shafts` and `--scene look` sets.
struct Stills {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    buf: wgpu::Buffer,
    w: u32,
    h: u32,
    row: u32,
}

impl Stills {
    fn new(app: &App) -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
        )
        .expect("adapter");
        let info = adapter.get_info();
        println!("adapter: {} | {:?} | {} {}", info.name, info.backend, info.driver, info.driver_info);
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: None,
                required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
                required_limits: adapter.limits(),
                memory_hints: Default::default(),
            },
            None,
        ))
        .expect("device");
        let (w, h) = (1920u32, 1080u32);
        let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut renderer = Renderer::new(&device, &queue, fmt, app.e.grid(), (w, h));
        if let Some(p) = &app.demo.looks_path {
            if let Ok(src) = std::fs::read_to_string(p) {
                let _ = renderer.set_looks(&device, &queue, &src);
            }
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shot"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let row = (w * 4).div_ceil(256) * 256;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self { device, queue, renderer, tex, view, buf, w, h, row }
    }

    /// Render `cam` 24 times (TAA converges), write `path`.bmp and print the
    /// median trace and whole-frame GPU times of the last 16 frames and the
    /// first frame's trace time.
    fn take(&mut self, app: &mut App, path: &str, cam: &Camera) {
        let (w, h) = (self.w, self.h);
        app.e.settings.dt = 0.0;
        app.e.settings.time = 0.0;
        app.e.settings.hotbar = None;
        app.e.settings.selected = None;
        self.renderer.reset_history();
        let mut trace_ms = Vec::new();
        let mut all_ms = Vec::new();
        for f in 0..24 {
            self.renderer.render(&self.device, &self.queue, &self.view, cam, w as f32 / h as f32, &app.e.settings, f);
            if let Some(t) = self.renderer.pass_times(&self.device) {
                trace_ms.push(t.trace);
                all_ms.push(t.total());
            }
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(enc.finish()));
        self.buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let data = self.buf.slice(..).get_mapped_range().to_vec();
        self.buf.unmap();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let s = (y * self.row) as usize;
            rgba.extend_from_slice(&data[s..s + (w * 4) as usize]);
        }
        let file = format!("{path}.bmp");
        write_bmp(&file, w, h, &rgba).expect("write bmp");
        // the first frame traces the whole sun map, the others a band of it
        let first = trace_ms.first().copied().unwrap_or(0.0);
        let mut rest = trace_ms.split_off(trace_ms.len().min(8));
        rest.sort_by(f64::total_cmp);
        let med = rest.get(rest.len() / 2).copied().unwrap_or(0.0);
        let mut all = all_ms.split_off(all_ms.len().min(8));
        all.sort_by(f64::total_cmp);
        let all_med = all.get(all.len() / 2).copied().unwrap_or(0.0);
        println!("{file}: trace pass {med:.2} ms, all passes {all_med:.2} ms (medians of {}), first frame {first:.2} ms", rest.len());
    }
}

/// A spot in the woods (eye height) from which the way to the sun meets a
/// trunk 3–20 m off: the nearest one to the densest woods.
fn trunk_before_sun(app: &App, sun: Vec3) -> Vec3 {
    let m = 10.0 * app.demo.params.res as f32;
    let (_, woods) = play::densest_woods(app);
    let shade = |eye: Vec3| -> bool {
        (1..200).map(|i| eye + sun * i as f32 * 0.1 * m).find(|p| app.e.sim.world.material(p.as_ivec3()) != AIR).is_some_and(|p| {
            let d = (p - eye).length() / m;
            (3.0..20.0).contains(&d) && play::is_wood(app.e.sim.world.material(p.as_ivec3()))
        })
    };
    for ring in 0..20 {
        for k in 0..(8 * ring.max(1)) {
            let a = k as f32 * std::f32::consts::TAU / (8 * ring.max(1)) as f32;
            let (x, z) = (woods.x + a.cos() * ring as f32 * m, woods.z + a.sin() * ring as f32 * m);
            let g = voxel_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32;
            let eye = Vec3::new(x, g + 1.6 * m, z);
            if app.e.sim.world.material(eye.as_ivec3()) == AIR && shade(eye) {
                return eye;
            }
        }
    }
    woods + Vec3::Y * 1.6 * m
}

/// `--shot DIR --scene shafts`: the densest woods against a morning and a
/// noon sun, the light shafts on and off.
fn shaft_shots(dir: &str) {
    let _ = std::fs::create_dir_all(dir);
    let mut app = App::new();
    let mut st = Stills::new(&app);
    let morning = Vec3::new(0.8, 0.3, 0.35).normalize();
    let eye = trunk_before_sun(&app, morning);
    for (tag, sun) in [("sabah", morning), ("ogle", Vec3::new(0.45, 0.8, 0.3))] {
        app.e.settings.sun_dir = sun.normalize();
        let az = Vec3::new(sun.x, 0.0, sun.z).normalize();
        let side = Vec3::new(-az.z, 0.0, az.x);
        let views = [
            ("gunese", az + Vec3::Y * 0.12),
            ("gunese_sol", az + side * 0.35 + Vec3::Y * 0.12),
            ("yandan", side + Vec3::Y * 0.1),
            ("arkadan", -az - Vec3::Y * 0.05),
        ];
        for (v, d) in views {
            let cam = Camera::look_at(eye, eye + d, 70.0);
            for (on, suffix) in [(true, ""), (false, "_kapali")] {
                app.e.settings.shafts = on;
                st.take(&mut app, &format!("{dir}/26_huzme_{tag}_{v}{suffix}"), &cam);
            }
        }
    }
}

/// `--shot DIR --scene look`: how the landscape looks under the default sun
/// (in the woods across and with the sun behind, from the meadow towards the
/// woods, from above) and under a low morning sun.
fn look_shots(dir: &str) {
    let _ = std::fs::create_dir_all(dir);
    let mut app = App::new();
    let m = 10.0 * app.demo.params.res as f32;
    let mut st = Stills::new(&app);
    let a = 0.6f32; // the demo's starting sun
    let day = Vec3::new(a.cos() * 0.8, a.sin(), 0.35).normalize();
    let morning = Vec3::new(0.8, 0.3, 0.35).normalize();
    let eye = trunk_before_sun(&app, morning);
    let az = Vec3::new(day.x, 0.0, day.z).normalize();
    let side = Vec3::new(-az.z, 0.0, az.x);
    // the meadow: 25 m out of the woods, on the side away from the sun
    let ground = |app: &App, p: Vec3| Vec3::new(p.x, voxel_core::gen::column(&app.demo.params, p.x as i32, p.z as i32).0 as f32, p.z);
    let edge = (app.demo.params.chunks.x.min(app.demo.params.chunks.z) * 32) as f32;
    let inside = |p: Vec3| p.x > 2.0 * m && p.z > 2.0 * m && p.x < edge - 2.0 * m && p.z < edge - 2.0 * m;
    let mut meadow = ground(&app, eye - az * 25.0 * m);
    for k in 0..32 {
        let ang = k as f32 * std::f32::consts::TAU / 16.0;
        let r = if k < 16 { 25.0 } else { 15.0 };
        let p = ground(&app, eye + Vec3::new(ang.cos(), 0.0, ang.sin()) * r * m);
        if inside(p) && play::woods_score(&app, p.x, p.z) == 0 && p.y > app.demo.params.wl() as f32 + 0.3 * m {
            meadow = p;
            break;
        }
    }
    let meadow_eye = meadow + Vec3::Y * 1.7 * m;
    app.e.settings.sun_dir = day;
    let views = [
        ("a_orman_karsiya", Camera::look_at(eye, eye + side - Vec3::Y * 0.08, 70.0)),
        ("b_orman_gunes_arkada", Camera::look_at(eye, eye - az - Vec3::Y * 0.12, 70.0)),
        ("c_cayirdan_ormana", Camera::look_at(meadow_eye, eye, 70.0)),
        ("d_yukaridan", Camera::look_at(eye + (Vec3::Y * 18.0 - az * 20.0) * m, eye + side * 10.0 * m, 70.0)),
    ];
    for (name, cam) in &views {
        st.take(&mut app, &format!("{dir}/{name}"), cam);
    }
    app.e.settings.sun_dir = morning;
    let maz = Vec3::new(morning.x, 0.0, morning.z).normalize();
    st.take(&mut app, &format!("{dir}/e_sabah_gunese"), &Camera::look_at(eye, eye + maz + Vec3::Y * 0.12, 70.0));
    st.take(&mut app, &format!("{dir}/f_sabah_gunes_arkada"), &Camera::look_at(eye, eye - maz - Vec3::Y * 0.1, 70.0));
}

/// Four landscape seeds, each from high above and from the bank by the
/// bridge, without plants and with them: `<seed>_<ustten|kopru>_<ciplak|bitkili>.bmp`,
/// and how long generating each world takes.
fn terrain_shots(dir: &str) {
    let _ = std::fs::create_dir_all(dir);
    let r = voxel_core::res();
    let m = 10.0 * r as f32;
    for seed in [1337u32, 7, 2024, 99] {
        for (trees, suffix) in [(false, "ciplak"), (true, "bitkili")] {
            let params = GenParams { seed, trees, ..GenParams::at_res(r) };
            let mut app = App::with_params(params.clone());
            let mut st = Stills::new(&app);
            let size = (params.chunks * 32).as_vec3();
            let c = Vec3::new(size.x * 0.5, 0.0, size.z * 0.5);
            let top = Camera::look_at(c + Vec3::new(0.0, 62.0 * m, -18.0 * m), c, 60.0);
            st.take(&mut app, &format!("{dir}/{seed}_ustten_{suffix}"), &top);
            st.take(&mut app, &format!("{dir}/{seed}_kopru_{suffix}"), &bridge_camera(&params));
        }
    }
}

/// The specimen row ([`voxel_core::flora::SPECIMENS`]): each tree from the
/// front (the side one-sided maples reach towards), with leaves and bare,
/// as `NN_yaprakli.bmp` / `NN_ciplak.bmp`; and how long generation takes.
fn tree_shots(dir: &str) {
    let _ = std::fs::create_dir_all(dir);
    let r = voxel_core::res();
    let m = 10.0 * r as f32;
    for (bare, suffix) in [(false, "yaprakli"), (true, "ciplak")] {
        let mut app = App::with_params(GenParams::specimens(r, bare));
        let t = Instant::now();
        let (_, bases) = voxel_core::flora::specimens(&app.demo.params, bare);
        println!("specimens ({suffix}): shapes in {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
        let mut st = Stills::new(&app);
        app.e.settings.sun_dir = Vec3::new(-0.35, 0.75, -0.55).normalize();
        app.e.settings.grass = false;
        for (i, base) in bases.iter().enumerate() {
            // further back for the bigger trees
            let k = voxel_core::flora::specimen_width(i) as f32 / 70.0;
            let eye = *base + Vec3::new(0.0, 2.6 * m * k, -11.0 * m * k);
            let cam = Camera::look_at(eye, *base + Vec3::new(0.0, 2.8 * m * k, 0.0), 34.0);
            st.take(&mut app, &format!("{dir}/{i:02}_{suffix}"), &cam);
        }
    }
}

fn forest_shots(dir: &str) {
    use voxel_core::material::ids;
    let _ = std::fs::create_dir_all(dir);
    let r = voxel_core::res();
    let k = r as f32 / 2.0; // engine cells per 5 cm model cell
    let mut app = App::with_params(GenParams::forest(r));
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(
        instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
    )
    .expect("adapter");
    let info = adapter.get_info();
    println!("adapter: {} | {:?} | {} {}", info.name, info.backend, info.driver, info.driver_info);
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            required_limits: adapter.limits(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("device");
    let (w, h) = (1280u32, 720u32);
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&device, &queue, fmt, app.e.grid(), (w, h));
    if let Some(p) = &app.demo.looks_path {
        let src = std::fs::read_to_string(p).unwrap_or_default();
        match renderer.set_looks(&device, &queue, &src) {
            Ok((n, g)) => println!("recipes: {} ({n} looks, {g} gradients)", p.display()),
            Err(e) => println!("recipes: {}:{e} (the built-in ones stay)", p.display()),
        }
    }
    let target = |size: (u32, u32), copy: bool| {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | if copy { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() };
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage,
            view_formats: &[],
        })
    };
    let tex = target((w, h), true);
    let view = tex.create_view(&Default::default());
    let row = (w * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    // a still: 16 frames for the temporal anti-aliasing at a frozen time;
    // returns the pixels (RGBA) for comparisons
    let take = |app: &mut App, renderer: &mut Renderer, name: &str, cam: &Camera, mode: i32, time: f32| -> Vec<u8> {
        upload(app, renderer, &device, &queue);
        let poses: Vec<(Vec3, voxel_core::glam::Quat)> = app.e.sim.bodies.iter().map(|b| (b.pos, b.rot)).collect();
        renderer.set_body_poses(&device, &queue, app.e.grid(), &poses);
        app.e.settings.debug_mode = mode;
        app.e.settings.dt = 0.0;
        app.e.settings.time = time;
        app.e.settings.hotbar = None;
        app.e.settings.selected = None;
        renderer.reset_history();
        for f in 0..16 {
            renderer.render(&device, &queue, &view, cam, w as f32 / h as f32, &app.e.settings, f);
        }
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let data = buf.slice(..).get_mapped_range().to_vec();
        buf.unmap();
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let s = (y * row) as usize;
            rgba.extend_from_slice(&data[s..s + (w * 4) as usize]);
        }
        let path = format!("{dir}/{name}.bmp");
        write_bmp(&path, w, h, &rgba).expect("write bmp");
        println!("{path}");
        rgba
    };
    // mean absolute difference per channel (0..255) and the share of pixels that differ
    let diff = |a: &[u8], b: &[u8]| {
        let (mut sum, mut px) = (0u64, 0u64);
        for (p, q) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            let d: u32 = (0..3).map(|i| (p[i] as i32 - q[i] as i32).unsigned_abs()).sum();
            sum += d as u64;
            px += (d > 6) as u64;
        }
        let n = (a.len() / 4) as f64;
        (sum as f64 / n / 3.0, px as f64 / n * 100.0)
    };
    let overview = forest_camera(r);
    let on = take(&mut app, &mut renderer, "20_orman_genel", &overview, 0, 0.0);
    renderer.set_looks_enabled(&queue, false);
    let off = take(&mut app, &mut renderer, "20b_orman_genel_katalog", &overview, 0, 0.0);
    renderer.set_looks_enabled(&queue, true);
    let (d, p) = diff(&on, &off);
    println!("recipes on vs off: mean difference {d:.1}/255, {p:.0} % of pixels changed");
    take(&mut app, &mut renderer, "20c_orman_yuzey_rengi", &overview, 4, 0.0);
    take(&mut app, &mut renderer, "20d_orman_normaller", &overview, 2, 0.0);
    take(&mut app, &mut renderer, "20e_orman_derinlik", &overview, 3, 0.0);

    // close-ups: the most central top cell of a material
    let (pink, copper, flower, path) = {
        let world = &app.e.sim.world;
        let dims = app.demo.params.chunks * 32;
        let centre = dims.as_vec3() * Vec3::new(0.5, 0.0, 0.5);
        let top_of = |m: u16| -> Option<IVec3> {
            let mut best: Option<(f32, IVec3)> = None;
            let step = (r / 2).max(1) as usize;
            for z in (0..dims.z).step_by(step * 4) {
                for x in (0..dims.x).step_by(step * 4) {
                    let mut y = dims.y - 1;
                    while y > 0 && world.material(IVec3::new(x, y, z)) == AIR {
                        y -= 1;
                    }
                    if world.material(IVec3::new(x, y, z)) == m {
                        let d = Vec3::new(x as f32, 0.0, z as f32).distance(centre);
                        if best.is_none_or(|b| d < b.0) {
                            best = Some((d, IVec3::new(x, y, z)));
                        }
                    }
                }
            }
            best.map(|b| b.1)
        };
        (top_of(ids::LEAVES_PINK), top_of(ids::LEAVES_COPPER), top_of(ids::FLOWER_CYAN).or_else(|| top_of(ids::FLOWER_CENTRE)), top_of(ids::PATH))
    };
    let m_cells = 10.0 * r as f32; // cells per metre
    let near = |c: IVec3, dist: f32, up: f32| {
        let t = c.as_vec3() + Vec3::splat(0.5);
        Camera::look_at(t + Vec3::new(0.7, up, 0.7).normalize() * dist * m_cells, t, 60.0)
    };
    if let Some(c) = pink {
        take(&mut app, &mut renderer, "21_orman_pembe_tac", &near(c, 1.4, 0.6), 0, 0.0);
    }
    if let Some(c) = copper {
        take(&mut app, &mut renderer, "21b_orman_bakir_tac", &near(c, 1.4, 0.6), 0, 0.0);
    }
    // flowers: the same view a second apart (the colours move)
    if let Some(c) = flower {
        let cam = near(c, 0.6, 0.9);
        let a = take(&mut app, &mut renderer, "22_orman_cicek_t0", &cam, 0, 0.0);
        let b = take(&mut app, &mut renderer, "22b_orman_cicek_t1", &cam, 0, 1.0);
        let (d, p) = diff(&a, &b);
        println!("flowers one second apart: mean difference {d:.1}/255, {p:.1} % of pixels changed");
    }
    // the path, and a terrace cut open next to it
    if let Some(c) = path {
        // stays inside the world: an edit that reaches past it is refused
        let mut cut = c + IVec3::new(0, -(6.0 * k) as i32, (14.0 * k) as i32);
        cut.y = cut.y.max((10.0 * k) as i32 + 1);
        let op_id = app.e.next_op();
        app.e.sim.submit(Command::Edit { op_id, shape: EditShape::Sphere { center: cut, radius: 10.0 * k }, material: AIR });
        for _ in 0..2 {
            app.e.sim.step();
        }

        upload(&mut app, &mut renderer, &device, &queue);
        let t = cut.as_vec3();
        let cam = Camera::look_at(t + Vec3::new(-0.9, 0.55, -1.1) * m_cells, t, 60.0);
        take(&mut app, &mut renderer, "23_orman_patika_kesit", &cam, 0, 0.0);
        take(&mut app, &mut renderer, "23b_orman_patika_kesit_yuzey", &cam, 4, 0.0);
    }
    // a block of a pink crown cut free on four sides and below (the crowns
    // touch each other, a cut trunk alone leaves them hanging): it falls and
    // turns, its pattern with it
    if let Some(top) = pink {
        let (half, depth, t) = ((10.0 * k) as i32, (16.0 * k) as i32, (2.0 * k) as i32);
        let (lo, hi) = (top - IVec3::new(half, depth, half), top + IVec3::new(half, depth, half));
        let centre = (lo + hi).as_vec3() * 0.5;
        let cam = Camera::look_at(centre + Vec3::new(1.8, 0.9, 1.8) * m_cells, centre - Vec3::Y * 0.5 * m_cells, 60.0);
        take(&mut app, &mut renderer, "24_orman_kesilecek_tac", &cam, 0, 0.0);
        let walls = [
            (IVec3::new(lo.x - t, lo.y - t, lo.z - t), IVec3::new(hi.x + t, lo.y, hi.z + t)),
            (IVec3::new(lo.x - t, lo.y, lo.z - t), IVec3::new(lo.x, hi.y, hi.z + t)),
            (IVec3::new(hi.x, lo.y, lo.z - t), IVec3::new(hi.x + t, hi.y, hi.z + t)),
            (IVec3::new(lo.x, lo.y, lo.z - t), IVec3::new(hi.x, hi.y, lo.z)),
            (IVec3::new(lo.x, lo.y, hi.z), IVec3::new(hi.x, hi.y, hi.z + t)),
        ];
        for (min, max) in walls {
            let op_id = app.e.next_op();
            app.e.sim.submit(Command::Edit { op_id, shape: EditShape::Box { min, max }, material: AIR });
        }
        let mut ticks = 0;
        while ticks < 400 && (app.e.sim.bodies.is_empty() || ticks < 80) {
            app.e.sim.step();
            ticks += 1;
        }
        upload(&mut app, &mut renderer, &device, &queue);
        let solid: usize = app.e.sim.bodies.iter().map(|b| b.solid).sum();
        assert_eq!(app.e.sim.counters.commands_rejected, 0, "an edit of the forest shots was rejected");
        println!(
            "tree top cut: {} bodies ({solid} cells) after {ticks} ticks, support searches over budget {}",
            app.e.sim.bodies.len(),
            app.e.sim.counters.support_budget_hits
        );
        let falling = take(&mut app, &mut renderer, "24b_orman_tac_dustu", &cam, 0, 0.0);
        // save and load: the pattern comes back where it was on the body
        let bytes = voxel_core::save::write_checkpoint(&app.e.sim, &app.demo.params);
        let (back, _) = voxel_core::save::read_checkpoint(&bytes).expect("load");
        let same = back.bodies.iter().zip(&app.e.sim.bodies).all(|(a, b)| a.pattern == b.pattern);
        app.e.replace_sim(back, None);
        app.e.take_uploads();
        renderer = Renderer::new(&device, &queue, fmt, app.e.grid(), (w, h));
        if let Some(p) = &app.demo.looks_path {
            let _ = renderer.set_looks(&device, &queue, &std::fs::read_to_string(p).unwrap_or_default());
        }
        let loaded = take(&mut app, &mut renderer, "24c_orman_tac_yuklendi", &cam, 0, 0.0);
        let (d, p) = diff(&falling, &loaded);
        println!("tree top after save and load: anchors equal {same}, mean difference {d:.2}/255, {p:.2} % of pixels changed");
    }

    // GPU time of the reference view at 1920 × 1080, recipes on and off,
    // alternating (thermal drift hits both)
    let big = (1920u32, 1080u32);
    let btex = target(big, false);
    let bview = btex.create_view(&Default::default());
    let mut timer = Renderer::new(&device, &queue, fmt, app.e.grid(), big);
    if let Some(p) = &app.demo.looks_path {
        let _ = timer.set_looks(&device, &queue, &std::fs::read_to_string(p).unwrap_or_default());
    }
    upload(&mut app, &mut timer, &device, &queue);
    let mut settings = FrameSettings { time: 0.0, dt: 0.0, ..FrameSettings::default() };
    settings.hotbar = None;
    let mut res_on = vec![];
    let mut res_off = vec![];
    let mut frame = 0;
    for round in 0..6 {
        let on = round % 2 == 0;
        timer.set_looks_enabled(&queue, on);
        let mut v = vec![];
        for _ in 0..60 {
            timer.render(&device, &queue, &bview, &overview, big.0 as f32 / big.1 as f32, &settings, frame);
            frame += 1;
            if let Some(t) = timer.pass_times(&device) {
                v.push(t.trace);
            }
        }
        v.sort_by(|a, b| a.total_cmp(b));
        if !v.is_empty() {
            let med = v[v.len() / 2];
            if on {
                res_on.push(med);
            } else {
                res_off.push(med);
            }
        }
    }
    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    println!(
        "forest 1920x1080 at {:.2} cm, trace median of 60 frames × 3 rounds: recipes on {:.2} ms {:?}, off {:.2} ms {:?}",
        10.0 / r as f32,
        avg(&res_on),
        res_on.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(),
        avg(&res_off),
        res_off.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>()
    );
    let st = app.e.sim.world.stats();
    println!(
        "forest world: {} chunks, heap {:.1} MiB, gpu pool {:.1} MiB",
        st.chunks,
        st.heap_bytes as f32 / 1048576.0,
        app.e.grid().pool.len() as f32 * 4.0 / 1048576.0
    );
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
        app.e.throw();
        assert!(app.e.held.is_none());
        app.tick();
        let v = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap().linvel.dot(fwd);
        assert!(v > 5.0, "thrown along the view: {v:.1} m/s");
    }
}
