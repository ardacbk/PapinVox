//! The benchmark (`--bench`): scripted runs with CPU and GPU times, written
//! as records tagged with the source revision.

use super::*;

/// Fixed camera path benchmark at 1920x1080: `papinvox-demo --bench`.
pub(crate) fn bench(landscape: GenParams) {
    if std::env::var("VOX_BENCH_ROWS").as_deref() == Ok("ground") {
        bench_ground(&mut App::with_params_cached(landscape));
        return;
    }
    let mut app = App::new();
    if std::env::var("VOX_BENCH_ROWS").as_deref() == Ok("recenter") {
        bench_recenter(&mut app);
        return;
    }
    if std::env::var("VOX_BENCH_ROWS").as_deref() == Ok("shimmer") {
        bench_shimmer(&mut app);
        return;
    }
    if std::env::var("VOX_BENCH_ROWS").as_deref() == Ok("upscale") {
        bench_upscale(&mut app);
        return;
    }
    if std::env::var("VOX_BENCH_ROWS").as_deref() == Ok("walkout") {
        bench_walkout(&mut app);
        return;
    }
    if std::env::var("VOX_BENCH_ROWS").as_deref() == Ok("flyfast") {
        bench_flyfast(&mut app);
        return;
    }
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(
        instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }),
    )
    .expect("adapter");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            // inside the passes too: the trace split into primary rays and shading
            required_features: adapter.features() & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
            required_limits: adapter.limits(),
            memory_hints: Default::default(),
        },
        None,
    ))
    .expect("device");
    let (w, h) = (1920u32, 1080u32);
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let t = Instant::now();
    let mut renderer = Renderer::new(&device, &queue, fmt, app.e.grid(), (w, h));
    println!("renderer (shaders and pipelines) built in {:.2} s", t.elapsed().as_secs_f32());
    let t = Instant::now();
    app.e.wait_lod();
    app.e.take_lod_changes();
    renderer.set_lod(&device, &queue, app.e.lod());
    renderer.set_near(&device, &queue, app.e.near());
    if let Some(px) = std::env::var("VOX_LOD_PX").ok().and_then(|v| v.parse().ok()) {
        renderer.lod_px = px;
    }
    println!("coarse levels: {} in {:.1} s, {} MB", renderer.lod_levels(), t.elapsed().as_secs_f32(), app.e.lod().map_or(0, |l| l.gpu_bytes() >> 20));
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
        // (copied out for VOX_BENCH_SHOTS)
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    // VOX_BENCH_SHOTS=dir: each row's last frame as dir/<row>.bmp, to compare
    // images before and after a change of the renderer
    let shots_dir = std::env::var("VOX_BENCH_SHOTS").ok();
    if let Some(d) = &shots_dir {
        let _ = std::fs::create_dir_all(d);
    }
    let mid = (app.demo.params.chunks * 32).as_vec3() * 0.5;
    let mut settings = FrameSettings::default();
    println!("bench: {} ({:?}, {} {}), {}x{}", info.name, info.backend, info.driver, info.driver_info, w, h);
    let _ = std::fs::create_dir_all("bench");
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let csv_path = format!("bench/bench_{stamp}.csv");
    let mut csv = format!(
        "# gpu={} backend={:?} driver={} {} res={}x{} cpus={} os={} seed={} gen=v{} voxel_cm={} vres={} source={}
profile,frame,ms,gpu_trace_ms,gpu_particles_ms,gpu_taa_ms,gpu_blit_ms,gpu_before_ms,gpu_primary_ms,gpu_shading_ms,gpu_after_ms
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
        papinvox_core::gen::GENERATOR_VERSION,
        papinvox_core::voxel_size_m() * 100.0,
        app.demo.params.res,
        source_id()
    );
    println!("source: {} | voxel {} cm", source_id(), papinvox_core::voxel_size_m() * 100.0);
    // looking down into the stream: the water-shading worst case
    let wx = mid.x - 90.0 * app.demo.params.res as f32;
    let wz = papinvox_core::gen::stream_center_z(&app.demo.params, wx);
    let wl = app.demo.params.wl() as f32;
    for (label, scale, shadows, ao, bodies, water, parts, taa, far) in [
        ("full quality", 1.0f32, true, true, 0usize, false, false, true, true),
        ("fast lighting", 1.0, true, true, 0, false, false, true, true),
        ("LOD off", 1.0, true, true, 0, false, false, true, true),
        ("far view", 1.0, true, true, 0, false, false, true, true),
        ("far view LOD off", 1.0, true, true, 0, false, false, true, true),
        ("far view no shadows", 1.0, false, true, 0, false, false, true, true),
        ("far view no shadows LOD off", 1.0, false, true, 0, false, false, true, true),
        ("far view bare", 1.0, false, false, 0, false, false, true, true),
        ("far view bare LOD off", 1.0, false, false, 0, false, false, true, true),
        ("far filter off", 1.0, true, true, 0, false, false, true, false),
        ("TAA off", 1.0, true, true, 0, false, false, false, true),
        ("no shadows", 1.0, false, true, 0, false, false, true, true),
        ("0.75 scale", 0.75, true, true, 0, false, false, true, true),
        ("0.67 scale", 0.67, true, true, 0, false, false, true, true),
        ("0.5 scale", 0.5, true, true, 0, false, false, true, true),
        ("near water", 1.0, true, true, 0, true, false, true, true),
        ("near water LOD off", 1.0, true, true, 0, true, false, true, true),
        ("grass off", 1.0, true, true, 0, false, false, true, true),
        ("recipes off", 1.0, true, true, 0, false, false, true, true),
        ("64k particles", 1.0, true, true, 0, false, true, true, true),
        ("falling leaves", 1.0, true, true, 32, false, false, true, true),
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
            "256 bodies brick" => papinvox_core::raycast::BodyFormat::Bricks,
            "256 bodies flat" => papinvox_core::raycast::BodyFormat::Flat,
            _ => papinvox_core::raycast::BodyFormat::Auto,
        };
        settings.taa = taa;
        settings.far_filter = far;
        settings.lod = !label.contains("LOD off");
        let outward = label.starts_with("far view");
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
            count: papinvox_core::effects::MAX_NEW_PER_FRAME,
            kind: Kind::Mote,
            size: 1,
            material: 0,
            life: (1000.0, 1000.0),
        };
        if bodies > 0 {
            // rotated 80 cm blocks (mixed materials, hollow centre) spread
            // over a disc under the orbiting camera: some in view, some behind
            // it, some only casting shadows into it
            use papinvox_core::glam::Quat;
            use papinvox_core::material::ids;
            let mut cells = vec![];
            let r = app.demo.params.res;
            let n = if label == "falling leaves" { 2 * r } else { 8 * r };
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
            if label == "falling leaves" {
                cells.retain(|(p, _)| (*p - IVec3::splat(r)).length_squared() <= r * r);
                for (_, m) in &mut cells {
                    *m = ids::LEAVES;
                }
            }
            app.e.sim.bodies.clear();
            for k in 0..bodies {
                // golden-angle spiral: even spread for any count
                let a = k as f32 * 2.399_963;
                let d = 160.0 * ((k as f32 + 0.5) / bodies as f32).sqrt();
                let s = r as f32;
                let pos = Vec3::new(mid.x + a.cos() * d * s, (145.0 + (k % 4) as f32 * 10.0) * s, mid.z + a.sin() * d * s);
                let rot = Quat::from_euler(papinvox_core::glam::EulerRot::XYZ, a, a * 0.7, a * 1.3);
                app.e.sim.spawn_body(papinvox_core::body::VoxelBody::from_local(0, IVec3::splat(n), &cells, pos, rot));
            }
            upload(&mut app, &mut renderer, &device, &queue);
            let poses: Vec<(Vec3, Quat)> = app.e.sim.bodies.iter().map(|b| (b.pos, b.rot)).collect();
            renderer.set_body_poses(&device, &queue, app.e.grid(), &poses);
        }
        renderer.render_scale = scale;
        renderer.resize(&device, (w, h));
        settings.shadows = shadows;
        settings.ao = ao;
        settings.fast_lighting = label == "fast lighting";
        let mut times = vec![];
        let mut gpu: Vec<papinvox_render::PassTimes> = vec![];
        for f in 0..(15 + 240) {
            let a = f as f32 / 240.0 * std::f32::consts::TAU;
            let s = app.demo.params.res as f32;
            let pos = mid + Vec3::new(a.cos() * 260.0, 120.0 + (a * 2.0).sin() * 40.0, a.sin() * 260.0) * s;
            let cam = if outward {
                // from inside the world near its edge, out over the far land
                let c = mid + Vec3::new(a.cos() * 200.0, 0.0, a.sin() * 200.0) * s;
                let c = Vec3::new(c.x, 190.0 * s, c.z);
                Camera::look_at(c, c + Vec3::new(a.cos(), -0.08, a.sin()), 70.0)
            } else if water {
                let c = Vec3::new(wx + a.cos() * 6.0 * s, wl, wz + a.sin() * 3.0 * s);
                Camera::look_at(c + Vec3::new(-14.0, 14.0, -10.0) * s, c + Vec3::new(6.0, -4.0, 2.0) * s, 70.0)
            } else {
                Camera::look_at(pos, Vec3::new(mid.x, 110.0 * s, mid.z), 70.0)
            };
            if parts && f < 4 {
                renderer.emit(&[cloud]);
            }
            let t = Instant::now();
            if label == "falling leaves" {
                // Repeat a one-second fall. Isolate rendering from the physics solver.
                let dt = (f % 60) as f32 / 60.0;
                let poses: Vec<_> = app.e.sim.bodies.iter().map(|b| (b.pos - Vec3::Y * (49.05 * s * dt * dt), b.rot)).collect();
                renderer.set_body_poses(&device, &queue, app.e.grid(), &poses);
            }
            // the live demo steps the ripples every frame: include them
            renderer.update_ripples(&device, &queue, ripple_center(&cam), 1.0 / 60.0, &[]);
            renderer.render(&device, &queue, &view, &cam, w as f32 / h as f32, &settings, f);
            device.poll(wgpu::Maintain::Wait);
            if f >= 15 {
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let g = renderer.pass_times(&device).unwrap_or_default();
                let optional = |v: Option<f64>| v.map(|ms| format!("{ms:.4}")).unwrap_or_default();
                csv.push_str(&format!(
                    "{label},{},{ms:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{}\n",
                    f - 15,
                    g.trace,
                    g.particles,
                    g.taa,
                    g.blit,
                    optional(g.before),
                    optional(g.primary),
                    optional(g.shading),
                    optional(g.after)
                ));
                times.push(ms);
                gpu.push(g);
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = times.iter().sum::<f64>() / times.len() as f64;
        let gavg = |f: fn(&papinvox_render::PassTimes) -> f64| gpu.iter().map(f).sum::<f64>() / gpu.len().max(1) as f64;
        let gpu_line = if gpu.iter().any(|g| g.total() > 0.0) {
            let split = match (gpu.iter().all(|g| g.primary.is_some()), gpu.iter().all(|g| g.shading.is_some())) {
                (true, true) => format!(
                    " (before {:.2} primary {:.2} shading {:.2} after {:.2})",
                    gavg(|g| g.before.unwrap_or(0.0)),
                    gavg(|g| g.primary.unwrap_or(0.0)),
                    gavg(|g| g.shading.unwrap_or(0.0)),
                    gavg(|g| g.after.unwrap_or(0.0))
                ),
                _ => String::new(),
            };
            format!(
                " | GPU trace {:.2}{split} particles {:.2} TAA {:.2} blit {:.2} ms",
                gavg(|g| g.trace),
                gavg(|g| g.particles),
                gavg(|g| g.taa),
                gavg(|g| g.blit)
            )
        } else {
            String::new()
        };
        let pct = |p: f64| times[((times.len() as f64 - 1.0) * p) as usize];
        if let Some(d) = &shots_dir {
            let rgba = read_rgba(&device, &queue, &tex, (w, h));
            let file = format!("{d}/{}.bmp", label.replace(' ', "_"));
            if let Err(e) = crate::offline::write_bmp(&file, w, h, &rgba) {
                eprintln!("{file}: {e}");
            }
        }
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

/// What a walker sees: at eye height at three places of the landscape given
/// on the command line and once from a height over the far land, a full turn
/// at each while walking on. The frames are the same in every run, so stills
/// (`VOX_BENCH_SHOTS`) of two builds can be compared pixel by pixel.
fn bench_ground(app: &mut App) {
    let m = Engine::cells_per_metre();
    app.e.wait_lod();
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (1920, 1080), &Config { auto_scale: false, ..Config::default() }).expect("benchmark device");
    let view = off.texture().create_view(&Default::default());
    let shots_dir = std::env::var("VOX_BENCH_SHOTS").ok();
    if let Some(d) = &shots_dir {
        let _ = std::fs::create_dir_all(d);
    }
    println!("ground: {} | source {} | voxel {} cm", app.e.gpu_info.adapter, source_id(), papinvox_core::voxel_size_m() * 100.0);
    let start = app.e.camera.clone();
    let mut all: Vec<(f64, papinvox_render::PassTimes)> = Vec::new();
    let mut frame = 0;
    for (name, dx, dz, up) in [("landing", 0.0, 0.0, 0.0), ("east", 32.0, 9.0, 0.0), ("south", -8.0, 34.0, 0.0), ("height", 0.0, 0.0, 14.0)] {
        app.e.walk_at(start.pos.x + dx * m, start.pos.z + dz * m);
        let eye = app.e.camera.pos + Vec3::Y * up * m;
        app.e.fly();
        // the far land follows from another thread: every run with all of it
        app.e.wait_lod();
        let mut spot = Vec::new();
        for f in -60i32..120 {
            let turn = f.max(0) as f32 / 120.0;
            app.e.camera = start.clone();
            app.e.camera.yaw = start.yaw + turn * std::f32::consts::TAU;
            app.e.camera.pitch = -0.12;
            app.e.camera.pos = eye + Vec3::new(start.yaw.cos(), 0.0, start.yaw.sin()) * (turn * 2.0 * m);
            let t = Instant::now();
            off.gfx.draw(&mut app.e, 1.0, 1.0 / 60.0, frame, &view);
            off.gfx.device.poll(wgpu::Maintain::Wait);
            frame += 1;
            if f >= 0 {
                spot.push((t.elapsed().as_secs_f64() * 1e3, off.gfx.renderer.pass_times(&off.gfx.device).unwrap_or_default()));
            }
            if let Some(d) = shots_dir.as_ref().filter(|_| f >= 0 && f % 40 == 20) {
                let _ = crate::offline::write_bmp(&format!("{d}/{name}-{f:03}.bmp"), 1920, 1080, &off.read_rgba());
            }
        }
        ground_line(name, &spot);
        all.append(&mut spot);
    }
    ground_line("all", &all);
}

fn ground_line(name: &str, frames: &[(f64, papinvox_render::PassTimes)]) {
    let mut ms: Vec<f64> = frames.iter().map(|f| f.0).collect();
    ms.sort_by(f64::total_cmp);
    let pct = |p: f64| ms[((ms.len() - 1) as f64 * p) as usize];
    let mean = |f: &dyn Fn(&papinvox_render::PassTimes) -> f64| frames.iter().map(|x| f(&x.1)).sum::<f64>() / frames.len() as f64;
    println!(
        "  {name:>8}: median {:.2} p95 {:.2} max {:.2} ms | GPU {:.2} = before {:.2} primary {:.2} shading {:.2} after {:.2} particles {:.2} TAA {:.2} blit {:.2}",
        pct(0.5),
        pct(0.95),
        pct(1.0),
        mean(&|t| t.total()),
        mean(&|t| t.before.unwrap_or(0.0)),
        mean(&|t| t.primary.unwrap_or(0.0)),
        mean(&|t| t.shading.unwrap_or(0.0)),
        mean(&|t| t.after.unwrap_or(0.0)),
        mean(&|t| t.particles),
        mean(&|t| t.taa),
        mean(&|t| t.blit)
    );
}

/// Cross the streaming threshold once at cruising speed, drawing through
/// the live upload path while the new terrain is built and transferred.
fn bench_recenter(app: &mut App) {
    let m = Engine::cells_per_metre();
    let mid = (app.demo.params.chunks * 32).as_vec3() * 0.5;
    app.e.wait_lod();
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (1920, 1080), &Config::default()).expect("benchmark device");
    let view = off.texture().create_view(&Default::default());
    let initial = app.e.lod().unwrap().levels[0].spec.origin;
    let mut times = Vec::new();
    let mut replaced = None;
    for f in 0..3600 {
        let eye = Vec3::new(mid.x + (58.0 + f as f32 * 14.0 / 60.0).min(106.0) * m, 32.0 * m, mid.z);
        app.e.camera = Camera::look_at(eye, eye + Vec3::new(0.8, -0.16, 0.6), 70.0);
        let start = Instant::now();
        app.e.sync_grid();
        off.gfx.draw(&mut app.e, 1.0, 1.0 / 60.0, f, &view);
        off.gfx.device.poll(wgpu::Maintain::Wait);
        if f >= 26 {
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            if replaced.is_none() && app.e.lod().unwrap().levels[0].spec.origin != initial {
                println!("replacement ready at {:.2} s, swap frame {:.2} ms", times.iter().sum::<f64>() * 0.001, times.last().unwrap());
                replaced = Some(f);
            }
        }
        if f >= 479 && replaced.is_some_and(|swap| f >= swap + 60) {
            break;
        }
    }
    assert!(replaced.is_some(), "distant windows did not move during flight");
    times.sort_by(f64::total_cmp);
    let pct = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
    println!("recenter: {} frames, median {:.2} ms, p95 {:.2} ms, p99 {:.2} ms, max {:.2} ms", times.len(), pct(0.5), pct(0.95), pct(0.99), pct(1.0));
}

/// Run out of the generated box across the land past it for 30 s, a tick
/// and a frame at a time: the land is loaded into the simulation ahead of
/// the walker and let go behind.
fn bench_walkout(app: &mut App) {
    let m = Engine::cells_per_metre();
    let size = app.e.size().as_vec3();
    // VOX_ENDLESS=0: the same run with the box's land alone simulated
    app.e.endless = std::env::var("VOX_ENDLESS").as_deref() != Ok("0");
    app.e.walk_at(size.x - 20.0 * m, size.z * 0.3);
    app.e.camera.yaw = 0.0;
    app.e.camera.pitch = -0.1;
    app.e.wait_lod();
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (1920, 1080), &Config::default()).expect("benchmark device");
    let view = off.texture().create_view(&Default::default());
    app.e.key(&mut app.demo, KeyCode::KeyW, true);
    app.e.key(&mut app.demo, KeyCode::ShiftLeft, true);
    // over what stands in the way
    app.e.key(&mut app.demo, KeyCode::Space, true);
    let start_x = app.e.player.as_ref().unwrap().pos.x;
    let (mut times, mut ticks) = (Vec::new(), Vec::new());
    for f in 0..1800 {
        let start = Instant::now();
        app.e.step(&mut app.demo);
        ticks.push(start.elapsed().as_secs_f64() * 1000.0);
        app.e.frame(&mut app.demo, 1.0 / 60.0);
        off.gfx.draw(&mut app.e, 1.0, 1.0 / 60.0, f, &view);
        off.gfx.device.poll(wgpu::Maintain::Wait);
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        if f % 300 == 299 {
            let p = app.e.player.as_ref().unwrap().pos / m;
            let mut seg: Vec<f64> = times[f as usize - 299..].to_vec();
            seg.sort_by(f64::total_cmp);
            let mut tk: Vec<f64> = ticks[f as usize - 299..].to_vec();
            tk.sort_by(f64::total_cmp);
            println!(
                "  to {:.0} s: at x {:.1} m (box ends at {:.0}), frame median {:.2} p95 {:.2} ms, tick median {:.2} p95 {:.2} max {:.2} ms",
                (f + 1) as f32 / 60.0,
                p.x,
                size.x / m,
                seg[150],
                seg[284],
                tk[150],
                tk[284],
                tk[299]
            );
        }
    }
    let pl = app.e.player.as_ref().unwrap();
    let (loaded, made, held) = app.e.sim.stream.as_ref().map_or((0, 0, 0), |st| (st.loaded_count, st.made_here, st.columns().len()));
    println!(
        "walkout (endless {}): {:.0} m out, on the ground {}, {loaded} columns loaded ({made} generated on the spot), {held} held now, chunks in the world {}",
        app.e.endless,
        (pl.pos.x - start_x) / m,
        pl.on_ground,
        app.e.sim.world.stats().chunks
    );
    println!("longest tick part loading land: {:.2} ms", app.e.sim.counters.max_stream_us as f64 / 1000.0);
    for (name, mut v) in [("frame", times), ("tick", ticks)] {
        v.sort_by(f64::total_cmp);
        let pct = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        println!("{name}: median {:.2} ms, p95 {:.2} ms, p99 {:.2} ms, max {:.2} ms", pct(0.5), pct(0.95), pct(0.99), pct(1.0));
    }
}

/// Fly low and fast (flying speed with Shift) out of the box and across the
/// land past it for 20 s, a tick and a frame at a time: how the land drawn
/// in fine cells and the land loaded into the simulation keep up.
fn bench_flyfast(app: &mut App) {
    let m = Engine::cells_per_metre();
    let size = app.e.size().as_vec3();
    app.e.endless = std::env::var("VOX_ENDLESS").as_deref() != Ok("0");
    let far = papinvox_core::far::FarLand::new(&app.demo.params).expect("a landscape");
    let ground = |e: &Engine, x: f32, z: f32| {
        if (0.0..size.x).contains(&x) && (0.0..size.z).contains(&z) {
            e.surface_y(x as i32, z as i32).map_or_else(|| far.ground_y(x, z), |y| y as f32 + 1.0)
        } else {
            far.ground_y(x, z)
        }
    };
    // VOX_FLY_MPS=30: another speed than the fast flight's (metres a second)
    let mps = std::env::var("VOX_FLY_MPS").ok().and_then(|v| v.parse().ok()).unwrap_or(app.e.controls.fly_fast_speed);
    let speed = mps * m / 60.0; // cells a tick
    let height = 4.0 * m;
    let (x0, z) = (size.x - 20.0 * m, size.z * 0.3);
    app.e.fly();
    let mut y = ground(&app.e, x0, z) + height;
    app.e.camera = Camera::look_at(Vec3::new(x0, y, z), Vec3::new(x0 + 1.0, y - 0.12, z), 70.0);
    app.e.wait_lod();
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (1920, 1080), &Config::default()).expect("benchmark device");
    let view = off.texture().create_view(&Default::default());
    let (mut times, mut ticks) = (Vec::new(), Vec::new());
    let (mut outside_near, mut unloaded_under) = (0, 0);
    let frames = 1200;
    for f in 0..frames {
        let x = x0 + speed * (f + 1) as f32;
        // a few metres over the ground, eased over bumps like a pilot would
        y += (ground(&app.e, x, z) + height - y) * 0.2;
        let (yaw, pitch) = (app.e.camera.yaw, app.e.camera.pitch);
        app.e.camera.pos = Vec3::new(x, y, z);
        (app.e.camera.yaw, app.e.camera.pitch) = (yaw, pitch);
        let start = Instant::now();
        app.e.step(&mut app.demo);
        ticks.push(start.elapsed().as_secs_f64() * 1000.0);
        app.e.frame(&mut app.demo, 1.0 / 60.0);
        off.gfx.draw(&mut app.e, 1.0, 1.0 / 60.0, f, &view);
        off.gfx.device.poll(wgpu::Maintain::Wait);
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        let out_of_box = x >= size.x;
        if out_of_box {
            let near_has = app.e.near().is_some_and(|l| {
                let (lo, hi) = (l.spec.origin, l.spec.origin + l.spec.dims);
                (lo.x as f32..hi.x as f32).contains(&x) && (lo.z as f32..hi.z as f32).contains(&z)
            });
            outside_near += (!near_has) as u32;
            let col = (x as i32).div_euclid(32);
            let cz = (z as i32).div_euclid(32);
            let loaded = app.e.sim.stream.as_ref().is_some_and(|st| st.columns().contains_key(&(col, cz)));
            unloaded_under += (!loaded) as u32;
        }
        if f % 300 == 299 {
            let mut seg: Vec<f64> = times[f as usize - 299..].to_vec();
            seg.sort_by(f64::total_cmp);
            let mut tk: Vec<f64> = ticks[f as usize - 299..].to_vec();
            tk.sort_by(f64::total_cmp);
            println!(
                "  to {:.0} s: at x {:.0} m, frame median {:.2} p95 {:.2} max {:.2} ms, tick median {:.2} p95 {:.2} max {:.2} ms",
                (f + 1) as f32 / 60.0,
                x / m,
                seg[150],
                seg[284],
                seg[299],
                tk[150],
                tk[284],
                tk[299]
            );
        }
    }
    let (loaded, made) = app.e.sim.stream.as_ref().map_or((0, 0), |st| (st.loaded_count, st.made_here));
    println!(
        "flyfast (endless {}): {:.0} m at {:.0} m/s, {loaded} columns loaded ({made} generated on the spot); eye past the fine window {outside_near} frames, over unloaded land {unloaded_under} frames",
        app.e.endless,
        speed * frames as f32 / m,
        speed * 60.0 / m
    );
    println!("longest tick part loading land: {:.2} ms", app.e.sim.counters.max_stream_us as f64 / 1000.0);
    let over = |v: &[f64], ms: f64| v.iter().filter(|&&t| t > ms).count();
    println!(
        "frames over 16.7 ms {}, over 33 ms {}; ticks over 8 ms {}, over the 25 ms budget (dropped in the app) {}",
        over(&times, 16.7),
        over(&times, 33.3),
        over(&ticks, 8.0),
        over(&ticks, 25.0)
    );
    for (name, mut v) in [("frame", times), ("tick", ticks)] {
        v.sort_by(f64::total_cmp);
        let pct = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        println!("{name}: median {:.2} ms, p95 {:.2} ms, p99 {:.2} ms, max {:.2} ms", pct(0.5), pct(0.95), pct(0.99), pct(1.0));
    }
}

/// Upscaling quality at 1920x1080: a still view of the far forests, one
/// inside the woods and the same turning, at each internal scale
/// (`VOX_UPSCALE_SCALES`, default 1,0.75,0.67). Writes the frames to
/// `output/upscale/<VOX_UPSCALE_TAG>_<view>_<scale>.bmp` and prints the mean
/// difference from the full-scale frame and the image's mean edge strength.
fn bench_upscale(app: &mut App) {
    let m = Engine::cells_per_metre();
    let size = app.e.size().as_vec3();
    let far = papinvox_core::far::FarLand::new(&app.demo.params).expect("a landscape");
    let scales: Vec<f32> =
        std::env::var("VOX_UPSCALE_SCALES").unwrap_or_else(|_| "1,0.75,0.67".into()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
    let tag = std::env::var("VOX_UPSCALE_TAG").unwrap_or_else(|_| "shot".into());
    let _ = std::fs::create_dir_all("output/upscale");
    let (w, h) = (1920usize, 1080usize);
    app.e.settings.clouds = 0.0;
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (w as u32, h as u32), &Config::default()).expect("benchmark device");
    let view = off.texture().create_view(&Default::default());
    let luma = |px: &[u8]| -> Vec<f32> { px.chunks(4).map(|c| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32).collect() };
    let edges = |l: &[f32]| -> f64 {
        let mut s = 0.0f64;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                s += (4.0 * l[i] - l[i - 1] - l[i + 1] - l[i - w] - l[i + w]).abs() as f64;
            }
        }
        s / ((w - 2) * (h - 2)) as f64
    };
    let mut f = 0u32;
    for (name, inside, turn) in [("forest", false, false), ("woods", true, false), ("turning", true, true)] {
        let (x, z) = if inside { (size.x * 0.3, size.z * 0.3) } else { (size.x - 6.0 * m, size.z * 0.3) };
        let eye = Vec3::new(x, far.ground_y(x, z) + 9.0 * m, z);
        // the coarse and near land built round this view before it is drawn
        app.e.camera = papinvox_render::Camera::look_at(eye, eye + Vec3::new(1.0, -0.12, 0.25), 60.0);
        app.e.wait_lod();
        let mut reference: Option<Vec<f32>> = None;
        for &scale in &scales {
            off.gfx.renderer.render_scale = scale;
            off.gfx.resize((w as u32, h as u32));
            let start = app.e.settings.time;
            for k in 0..96u32 {
                // turning: 40 degrees a second for the last 30 frames
                let yaw = if turn { (k.saturating_sub(66) as f32 / 60.0) * 0.7 } else { 0.0 };
                let dir = Vec3::new(yaw.cos() - 0.25 * yaw.sin(), -0.12, 0.25 * yaw.cos() + yaw.sin());
                app.e.camera = papinvox_render::Camera::look_at(eye, eye + dir, 60.0);
                app.e.settings.time = start + k as f32 / 60.0;
                off.gfx.draw(&mut app.e, 1.0, 1.0 / 60.0, f, &view);
                f += 1;
            }
            app.e.settings.time = start;
            let px = off.read_rgba();
            let _ = crate::offline::write_bmp(&format!("output/upscale/{tag}_{name}_{scale}.bmp"), w as u32, h as u32, &px);
            let l = luma(&px);
            let diff = reference.as_ref().map(|r| r.iter().zip(&l).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / l.len() as f64);
            println!("upscale {name} {scale}: edges {:.3}, difference from full scale {}", edges(&l), diff.map_or("-".into(), |d| format!("{d:.3}")));
            if reference.is_none() {
                reference = Some(l);
            }
        }
    }
}

/// How much a still view of the forests past the box flickers: the mean
/// change of a pixel from one frame to the next (0-255, over the band of
/// distant trees), the camera still and the wind blowing, TAA on. Writes
/// where it flickers to output/shimmer_map.bmp.
fn bench_shimmer(app: &mut App) {
    let m = Engine::cells_per_metre();
    let size = app.e.size().as_vec3();
    let far = papinvox_core::far::FarLand::new(&app.demo.params).expect("a landscape");
    // VOX_SHIMMER_IN=1: from the middle of the box, over its own trees
    let inside = std::env::var("VOX_SHIMMER_IN").is_ok();
    let (x, z) = if inside { (size.x * 0.3, size.z * 0.3) } else { (size.x - 6.0 * m, size.z * 0.3) };
    let eye = Vec3::new(x, far.ground_y(x, z) + 9.0 * m, z);
    app.e.camera = Camera::look_at(eye, eye + Vec3::new(1.0, -0.12, 0.25), 60.0);
    app.e.settings.clouds = 0.0;
    if let Some(v) = std::env::var("VOX_SWAY").ok().and_then(|v| v.parse().ok()) {
        app.e.settings.sway = v;
    }
    app.e.wait_lod();
    // VOX_SHIMMER_SCALE=0.75: the same view traced at a lower internal scale
    let mut config = Config::default();
    if let Some(s) = std::env::var("VOX_SHIMMER_SCALE").ok().and_then(|v| v.parse().ok()) {
        config.render_scale = s;
    }
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (960, 540), &config).expect("benchmark device");
    let view = off.texture().create_view(&Default::default());
    let (mut last, mut sum, mut n) = (None::<Vec<u8>>, 0.0f64, 0u64);
    let mut hist = [0u64; 4];
    let mut map = vec![0f32; 960 * 540];
    for f in 0..240u32 {
        app.e.settings.time += 1.0 / 60.0;
        off.gfx.draw(&mut app.e, 1.0, 1.0 / 60.0, f, &view);
        let px = off.read_rgba();
        if f >= 120 {
            if let Some(prev) = &last {
                for (k, v) in map.iter_mut().enumerate() {
                    let i = k * 4;
                    *v += (0..3).map(|c| (px[i + c] as i32 - prev[i + c] as i32).abs()).sum::<i32>() as f32 / 3.0;
                }
                for y in 50..250 {
                    for x in 0..960 {
                        let i = (y * 960 + x) * 4;
                        let d: i32 = (0..3).map(|c| (px[i + c] as i32 - prev[i + c] as i32).abs()).sum::<i32>() / 3;
                        sum += d as f64;
                        n += 1;
                        hist[match d {
                            0..=1 => 0,
                            2..=5 => 1,
                            6..=15 => 2,
                            _ => 3,
                        }] += 1;
                    }
                }
            }
            if f == 239 {
                let _ = crate::offline::write_bmp("output/shimmer.bmp", 960, 540, &px);
            }
        }
        last = Some(px);
    }
    let heat: Vec<u8> = map
        .iter()
        .flat_map(|v| {
            let a = (v / 119.0 * 40.0).min(255.0) as u8;
            [a, a, a, 255]
        })
        .collect();
    let _ = crate::offline::write_bmp("output/shimmer_map.bmp", 960, 540, &heat);
    let pc = |k: usize| 100.0 * hist[k] as f64 / n as f64;
    println!(
        "shimmer: mean change {:.3} per frame; pixels changing 0-1 {:.1}%, 2-5 {:.1}%, 6-15 {:.1}%, >15 {:.2}%",
        sum / n as f64,
        pc(0),
        pc(1),
        pc(2),
        pc(3)
    );
}

/// Source revision for bench records: short commit, plus the number of
/// changed tracked files when the tree is dirty ("?" outside a git checkout).
pub(crate) fn source_id() -> String {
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

/// The texture's pixels (RGBA8, rows top to bottom).
fn read_rgba(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, (w, h): (u32, u32)) -> Vec<u8> {
    let row = (w * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit(Some(enc.finish()));
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let data = buf.slice(..).get_mapped_range();
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let s = (y * row) as usize;
        rgba.extend_from_slice(&data[s..s + (w * 4) as usize]);
    }
    rgba
}
