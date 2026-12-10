//! Shared by the offline tools: uploading the world, stepping the effects,
//! writing images, and the offscreen stills renderer with GPU timings.

use super::*;

/// Offline tools: bring the GPU mirror up to date after stepping the
/// simulation by hand and send the changes to `renderer`. Returns the index
/// entries and pool records sent.
pub(crate) fn upload(app: &mut App, renderer: &mut Renderer, device: &wgpu::Device, queue: &wgpu::Queue) -> (usize, usize) {
    app.e.sync_grid();
    let mut n = (0, 0);
    for up in app.e.take_uploads() {
        n.0 += up.index_entries.len();
        n.1 += up.pool_ranges.len();
        renderer.apply_upload(device, queue, app.e.grid(), &up);
    }
    n
}

pub(crate) fn write_bmp(path: &str, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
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

/// Where the ripple window is centred: 8 m in front of the camera, so the
/// window (25.6 m) covers what the camera looks at.
/// Offline tools: one frame of effects (emit from the last tick, move them
/// on the GPU) without drawing.
pub(crate) fn fx_step(app: &mut App, renderer: &mut Renderer, device: &wgpu::Device, queue: &wgpu::Queue) {
    app.e.effects.begin_frame();
    app.e.effects.update(&mut app.e.sim);
    renderer.emit(&app.e.effects.emitters);
    renderer.simulate_effects(device, queue, DT as f32);
}

pub(crate) fn ripple_center(cam: &Camera) -> Vec3 {
    cam.pos + cam.forward() * (80.0 * papinvox_core::res() as f32)
}

/// Offscreen 1920 × 1080 stills with the GPU time of the trace pass (as the
/// play route renders), for the `--scene shafts` and `--scene look` sets.
pub(crate) struct Stills {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) renderer: Renderer,
    pub(crate) tex: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) buf: wgpu::Buffer,
    pub(crate) w: u32,
    pub(crate) h: u32,
    pub(crate) row: u32,
    /// Animation time (s) the stills are drawn at.
    pub(crate) time: f32,
}

impl Stills {
    pub(crate) fn new(app: &App) -> Self {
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
        Self { device, queue, renderer, tex, view, buf, w, h, row, time: 0.0 }
    }

    /// Render `cam` 24 times (TAA converges), write `path`.bmp and print the
    /// median trace and whole-frame GPU times of the last 16 frames and the
    /// first frame's trace time.
    pub(crate) fn take(&mut self, app: &mut App, path: &str, cam: &Camera) {
        let (w, h) = (self.w, self.h);
        app.e.settings.dt = 0.0;
        app.e.settings.time = self.time;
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
pub(crate) fn trunk_before_sun(app: &App, sun: Vec3) -> Vec3 {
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
            let g = papinvox_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32;
            let eye = Vec3::new(x, g + 1.6 * m, z);
            if app.e.sim.world.material(eye.as_ivec3()) == AIR && shade(eye) {
                return eye;
            }
        }
    }
    woods + Vec3::Y * 1.6 * m
}
