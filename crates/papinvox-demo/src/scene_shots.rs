//! Screenshot sets of the other scenes (`--shot <dir> --scene shafts | look |
//! meadow | terrain | trees | forest`).

use super::*;

/// `--shot DIR --scene shafts`: the densest woods against a morning and a
/// noon sun, the light shafts on and off.
pub(crate) fn shaft_shots(dir: &str) {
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
pub(crate) fn look_shots(dir: &str) {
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
    let ground = |app: &App, p: Vec3| Vec3::new(p.x, papinvox_core::gen::column(&app.demo.params, p.x as i32, p.z as i32).0 as f32, p.z);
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
pub(crate) fn terrain_shots(dir: &str) {
    let _ = std::fs::create_dir_all(dir);
    let r = papinvox_core::res();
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

/// The specimen row ([`papinvox_core::flora::SPECIMENS`]): each tree from the
/// front (the side one-sided maples reach towards), with leaves and bare,
/// as `NN_yaprakli.bmp` / `NN_ciplak.bmp`; and how long generation takes.
pub(crate) fn tree_shots(dir: &str) {
    let _ = std::fs::create_dir_all(dir);
    let r = papinvox_core::res();
    let m = 10.0 * r as f32;
    for (bare, suffix) in [(false, "yaprakli"), (true, "ciplak")] {
        let mut app = App::with_params(GenParams::specimens(r, bare));
        let t = Instant::now();
        let (_, bases) = papinvox_core::flora::specimens(&app.demo.params, bare);
        println!("specimens ({suffix}): shapes in {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
        let mut st = Stills::new(&app);
        app.e.settings.sun_dir = Vec3::new(-0.35, 0.75, -0.55).normalize();
        app.e.settings.grass = false;
        for (i, base) in bases.iter().enumerate() {
            // further back for the bigger trees
            let k = papinvox_core::flora::specimen_width(i) as f32 / 70.0;
            let eye = *base + Vec3::new(0.0, 3.0 * m * k, -13.0 * m * k);
            let cam = Camera::look_at(eye, *base + Vec3::new(0.0, 4.0 * m * k, 0.0), 34.0);
            st.take(&mut app, &format!("{dir}/{i:02}_{suffix}"), &cam);
        }
    }
}

/// The forest scene offscreen (`--shot <dir> --scene forest`): stills with
/// the appearance recipes on and off, the debug views, close-ups of a
/// canopy, the path cut open and the flowers moving, a cut tree top falling
/// and the same after save and load, and GPU times of the reference view at
/// 1920 × 1080 with and without the recipes.
pub(crate) fn forest_shots(dir: &str) {
    use papinvox_core::material::ids;
    let _ = std::fs::create_dir_all(dir);
    let r = papinvox_core::res();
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
        let poses: Vec<(Vec3, papinvox_core::glam::Quat)> = app.e.sim.bodies.iter().map(|b| (b.pos, b.rot)).collect();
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
        let bytes = papinvox_core::save::write_checkpoint(&app.e.sim, &app.demo.params);
        let (back, _) = papinvox_core::save::read_checkpoint(&bytes).expect("load");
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

/// `--shot DIR --scene meadow`: the edge of the woods from a meadow at eye
/// height under a low late-afternoon sun behind the eye and to the side
/// (the crowns lit from the side), three headings, one into the sun from
/// the meadow, one view from inside the woods towards the sun, and five
/// frames of the first view half a second apart (the wind).
/// The same spot is found again from the seed, so the set can be compared
/// across changes.
pub(crate) fn meadow_shots(dir: &str) {
    let _ = std::fs::create_dir_all(dir);
    let mut app = App::new();
    let m = 10.0 * app.demo.params.res as f32;
    let (_, woods) = play::densest_woods(&app);
    let ground = |app: &App, x: f32, z: f32| Vec3::new(x, papinvox_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32, z);
    let edge = (app.demo.params.chunks.x.min(app.demo.params.chunks.z) * 32) as f32;
    let inside = |p: Vec3| p.x > 3.0 * m && p.z > 3.0 * m && p.x < edge - 3.0 * m && p.z < edge - 3.0 * m;
    let wl = app.demo.params.wl() as f32;
    // how far the eye sees towards `to` before something stands in the way
    let clear = |app: &App, eye: Vec3, to: Vec3| -> f32 {
        let d = (to - eye).normalize_or(Vec3::X);
        (1..160).map(|i| i as f32 * 0.25).find(|&t| app.e.sim.world.material((eye + d * t * m).as_ivec3()) != AIR).unwrap_or(40.0)
    };
    // a red broad crown with others round it, seen from 11-15 m off over
    // open ground: no crown overhead, nothing in between
    let flora = papinvox_core::gen::landscape_flora(&app.demo.params);
    let broad = &flora.broadleaves;
    let mut best: Option<(i32, Vec3, Vec3)> = None;
    for &(t, leaf) in broad {
        if leaf != papinvox_core::material::ids::LEAVES_COPPER || !inside(t) {
            continue;
        }
        let company = broad.iter().filter(|(q, _)| q.distance(t) < 14.0 * m).count() as i32;
        if best.is_some_and(|b| company <= b.0) {
            continue;
        }
        for k in 0..48 {
            let a = k as f32 * std::f32::consts::TAU / 16.0;
            let dist = [11.0, 13.0, 15.0][k / 16] * m;
            let p = ground(&app, t.x + a.cos() * dist, t.z + a.sin() * dist);
            let eye = p + Vec3::Y * 1.7 * m;
            if !inside(p) || p.y < wl + 0.5 * m || (p.y - t.y).abs() > 1.5 * m || app.e.sim.world.material(eye.as_ivec3()) != AIR {
                continue;
            }
            // open round the eye: towards the tree, up, and the three headings
            let ahead = |yaw: f32| {
                let a = (t.z - p.z).atan2(t.x - p.x) + yaw;
                eye + Vec3::new(a.cos(), 0.25, a.sin())
            };
            if clear(&app, eye, t + Vec3::Y * 3.5 * m) > dist / m - 6.0
                && clear(&app, eye, eye + Vec3::Y * 3.0 * m) > 8.0
                && [-0.45, 0.0, 0.45].iter().all(|&y| clear(&app, eye, ahead(y)) > 5.0)
            {
                best = Some((company, p, t));
                break;
            }
        }
    }
    let (spot, woods) = best.map_or((woods, woods), |b| (b.1, b.2 + Vec3::Y * 1.8 * m));
    let eye = spot + Vec3::Y * 1.7 * m;
    let to_woods = Vec3::new(woods.x - eye.x, 0.0, woods.z - eye.z).normalize_or(Vec3::X);
    let az = to_woods.z.atan2(to_woods.x);
    // the sun as high as at the game's starting hour, behind the eye and to the
    // right: the crowns lit from the side, their shadows long on the meadow
    let (sa, el) = (az + std::f32::consts::PI - 0.9, papinvox_render::sun_at(papinvox_render::DEFAULT_HOUR).y.asin());
    let sun = Vec3::new(sa.cos() * el.cos(), el.sin(), sa.sin() * el.cos());
    app.e.settings.sun_dir = sun;
    // a summer sky with a few clouds
    app.e.settings.clouds = 0.2;
    println!("meadow shots: eye {eye}, woods {woods}, sun {sun}");
    let mut st = Stills::new(&app);
    let look = |yaw: f32, pitch: f32| {
        let a = az + yaw;
        Camera::look_at(eye, eye + Vec3::new(a.cos(), pitch, a.sin()), 75.0)
    };
    let views = [
        ("a_cayir_orman", look(0.0, 0.3)),
        ("b_sol", look(-0.45, 0.22)),
        ("c_sag", look(0.45, 0.22)),
        ("f_gunese_karsi", look(std::f32::consts::PI - 0.9, 0.12)),
    ];
    for (name, cam) in &views {
        st.take(&mut app, &format!("{dir}/{name}"), cam);
    }
    let inner = trunk_before_sun(&app, sun);
    let saz = Vec3::new(sun.x, 0.0, sun.z).normalize();
    st.take(&mut app, &format!("{dir}/d_orman_ici_gunese"), &Camera::look_at(inner, inner + saz + Vec3::Y * 0.25, 75.0));
    for k in 0..5 {
        st.time = 3.0 + 0.5 * k as f32;
        st.take(&mut app, &format!("{dir}/e_ruzgar_{k}"), &views[0].1);
    }
}
