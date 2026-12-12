//! The main screenshot set (`--shot <dir>`): views of the valley, water,
//! bodies, editing and the far views, with timings.

use super::*;

/// Headless GPU screenshots: `papinvox-demo --shot <dir>`.
pub(crate) fn shots(dir: &str, only_far: bool) {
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
    let t = Instant::now();
    app.e.wait_lod();
    app.e.take_lod_changes();
    renderer.set_lod(&device, &queue, app.e.lod());
    renderer.set_near(&device, &queue, app.e.near());
    if let Some(px) = std::env::var("VOX_LOD_PX").ok().and_then(|v| v.parse().ok()) {
        renderer.lod_px = px;
    }
    println!("coarse levels: {} in {:.1} s", renderer.lod_levels(), t.elapsed().as_secs_f32());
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
    let bridge_z = papinvox_core::gen::stream_center_z(&app.demo.params, mid.x);
    // `step`: camera motion per frame (the still ends at `cam`); `taa` off renders one frame
    let take_ex = |app: &mut App, renderer: &mut Renderer, name: &str, cam: Camera, mode: i32, step: Vec3, taa: bool| {
        upload(app, renderer, &device, &queue);
        let poses: Vec<(Vec3, papinvox_core::glam::Quat)> = app.e.sim.bodies.iter().map(|b| (b.pos, b.rot)).collect();
        renderer.set_body_poses(&device, &queue, app.e.grid(), &poses);
        app.e.settings.debug_mode = mode;
        // the effects hold still while the still converges
        app.e.settings.dt = 0.0;
        app.e.camera = cam;
        app.e.settings.selected = app.pick().map(|h| (h.cell, h.normal));
        app.e.settings.brush_radius = app.e.controls.brush;
        app.e.settings.cube_brush = app.e.controls.cube_brush;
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
    // VOX_SHOTS=landing: standing on the far land 600 m past the world's
    // edge, where a fast flight lands; near and over the land, with the
    // far filter on and off
    if std::env::var("VOX_SHOTS").as_deref() == Ok("landing") {
        let m = 10.0 * s;
        app.e.walk_at(676.0 * m, -174.0 * m);
        let eye = app.e.camera.pos + Vec3::Y * (1.6 * m);
        let yaw = 297f32.to_radians();
        let dir = Vec3::new(yaw.sin(), -0.12, -yaw.cos());
        let cam = Camera::look_at(eye, eye + dir, 70.0);
        app.e.camera = cam.clone();
        app.e.wait_lod();
        app.e.take_lod_changes();
        renderer.set_lod(&device, &queue, app.e.lod());
        renderer.set_near(&device, &queue, app.e.near());
        take(&mut app, &mut renderer, "landing", cam.clone(), 0);
        app.e.settings.far_filter = false;
        take(&mut app, &mut renderer, "landing_filter_off", cam.clone(), 0);
        // a view over the land from a little higher
        let eye = eye + Vec3::Y * (6.0 * m);
        let far = Camera::look_at(eye, eye + Vec3::new(yaw.sin(), -0.05, -yaw.cos()), 70.0);
        take(&mut app, &mut renderer, "view_filter_off", far.clone(), 0);
        app.e.settings.far_filter = true;
        take(&mut app, &mut renderer, "view_filter_on", far, 0);
        return;
    }
    if std::env::var("VOX_SHOTS").as_deref() == Ok("horizon") {
        let eye = Vec3::new(42.0, 67.0, 48.0) * (10.0 * s);
        for (name, dir) in [("valley", Vec3::new(0.68, -0.15, 0.72)), ("ridge", Vec3::new(-0.8, -0.09, -0.6))] {
            take(&mut app, &mut renderer, name, Camera::look_at(eye, eye + dir, 70.0), 0);
        }
        return;
    }
    // Look back into the valley from beyond its east edge. Rays here meet
    // exterior trees and ground before entering the editable world.
    let eye = Vec3::new(80.0, 21.0, 63.0) * (10.0 * s);
    let inward = Camera::look_at(eye, eye + Vec3::new(-1.0, -0.28, -0.42), 70.0);
    take(&mut app, &mut renderer, "02q_exterior_foreground", inward, 0);
    if std::env::var("VOX_SHOTS").as_deref() == Ok("exterior") {
        // Beyond the original outermost window, stand on generated ground
        // and wait for the travelling windows before looking down the slope.
        app.e.walk_at(4200.0 * 10.0 * s, -1200.0 * 10.0 * s);
        let eye = app.e.camera.pos + Vec3::Y * (8.0 * 10.0 * s);
        let cam = Camera::look_at(eye, eye + Vec3::new(0.7, -0.35, 0.5), 70.0);
        app.e.camera = cam.clone();
        app.e.wait_lod();
        app.e.take_lod_changes();
        renderer.set_lod(&device, &queue, app.e.lod());
        renderer.set_near(&device, &queue, app.e.near());
        take(&mut app, &mut renderer, "02r_exterior_travel", cam, 0);
        return;
    }
    let overview = Camera::look_at(Vec3::new(-60.0, 330.0, -60.0) * s, Vec3::new(mid.x, 110.0 * s, mid.z), 70.0);
    let bridge = bridge_camera(&app.demo.params);
    let _ = bridge_z;
    take(&mut app, &mut renderer, "01_genel", overview.clone(), 0);
    // the landscape's plants up close (VOX_SHOTS=flora: only these)
    {
        use papinvox_core::material::{ids, is_foliage};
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
        let flora = papinvox_core::gen::landscape_flora(&app.demo.params);
        let dry = |t: &&Vec3| {
            let (g, top) = papinvox_core::gen::column(&app.demo.params, t.x as i32, t.z as i32);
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
                                | ids::LEAVES_LIME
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
    let wz = papinvox_core::gen::stream_center_z(&app.demo.params, wx);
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
    let (eh, _) = papinvox_core::gen::column(&app.demo.params, ex as i32, ez as i32);
    let far = Camera::look_at(Vec3::new(ex, eh as f32 + 17.0 * s, ez), Vec3::new(mid.x + 100.0 * s, eh as f32 + 5.0 * s, mid.z + 200.0 * s), 70.0);
    let walk = (far.forward() * Vec3::new(1.0, 0.0, 1.0)).normalize_or_zero() * (1.4 / 60.0 / papinvox_core::voxel_size_m());
    // the far land: from the world's edge out over it, from a hill top,
    // from high above; with the coarse levels and without
    let edge = Vec3::new(mid.x + 280.0 * s, 0.0, mid.z - 150.0 * s);
    let (gh, _) = papinvox_core::gen::column(&app.demo.params, edge.x as i32, edge.z as i32);
    let out = Camera::look_at(Vec3::new(edge.x, gh as f32 + 17.0 * s, edge.z), Vec3::new(edge.x + 1000.0 * s, gh as f32 - 20.0 * s, edge.z - 300.0 * s), 70.0);
    let high = Camera::look_at(mid + Vec3::new(0.0, 1500.0 * s, 0.0), mid + Vec3::new(3000.0 * s, 300.0 * s, 1500.0 * s), 70.0);
    let back = Camera::look_at(Vec3::new(edge.x + 900.0 * s, gh as f32 + 400.0 * s, edge.z - 200.0 * s), mid, 70.0);
    for (name, cam) in [("02l_lod_disari", &out), ("02m_lod_yuksek", &high), ("02n_lod_geri_bakis", &back), ("02o_lod_tepe", &far)] {
        take_ex(&mut app, &mut renderer, name, cam.clone(), 0, Vec3::ZERO, true);
        app.e.settings.lod = false;
        take_ex(&mut app, &mut renderer, &format!("{name}_kapali"), cam.clone(), 0, Vec3::ZERO, true);
        app.e.settings.lod = true;
    }
    take_ex(&mut app, &mut renderer, "02p_lod_adimlar", out.clone(), 1, Vec3::ZERO, false);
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
    let (gh, _) = papinvox_core::gen::column(&app.demo.params, gx, gz);
    let target = Vec3::new(gx as f32, gh as f32, gz as f32);
    let look = Camera::look_at(target + Vec3::new(-48.0, 42.0, 40.0) * s, target + Vec3::new(8.0, 0.0, 0.0) * s, 70.0);
    // explicit, replayable edits: a crater, a brick tower and a glow stone
    let c = target.as_ivec3();
    let edits = [
        (EditShape::Sphere { center: c, radius: 16.5 * s }, AIR),
        (EditShape::Box { min: c + IVec3::new(24, -6, -4) * r, max: c + IVec3::new(32, 46, 4) * r }, papinvox_core::material::ids::BRICK),
        (EditShape::Sphere { center: c + IVec3::new(-4, -10, 0) * r, radius: 3.5 * s }, papinvox_core::material::ids::GLOW),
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
    let zc = papinvox_core::gen::stream_center_z(&app.demo.params, (x0 + x1) as f32 * 0.5).round() as i32;
    let (wl, deck) = (app.demo.params.wl(), app.demo.params.wl() + 14 * r);
    // the deck ends where the banks rise (generator v2): follow its planks
    // out from the middle and cut 30 cm in from each end
    let deck_end = |dir: i32| {
        let mut z = zc;
        while app.e.sim.world.material(IVec3::new((x0 + x1) / 2, deck, z + dir)) == papinvox_core::material::ids::PLANKS {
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
            let bz = papinvox_core::gen::stream_center_z(&app.demo.params, mid.x);
            let at = Vec3::new(mid.x, app.demo.params.wl() as f32, bz);
            // over the stream, 6 m upstream of the bridge
            let ex = mid.x - 60.0 * rf;
            let eye = Vec3::new(ex, app.demo.params.wl() as f32 + 26.0 * rf, papinvox_core::gen::stream_center_z(&app.demo.params, ex));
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
    // The floating deck seen from under the water
    if let Some(deck) = app.e.sim.bodies.iter().min_by_key(|b| b.solid) {
        let (lo, hi) = deck.world_aabb();
        let c = (lo + hi) * 0.5;
        let p = &app.demo.params;
        let s = p.res as f32;
        let cx = c.x - 26.0 * s;
        let eye = Vec3::new(cx, p.wl() as f32 - 5.0 * s, papinvox_core::gen::stream_center_z(p, cx));
        let in_water = app.e.sim.world.material(eye.floor().as_ivec3()) == papinvox_core::material::ids::WATER;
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
    let vm = papinvox_core::voxel_size_m();
    let sx = mid.x as i32 - 200 * r;
    let sz = bridge_z as i32 - 120 * r;
    let (sh, _) = papinvox_core::gen::column(&app.demo.params, sx, sz);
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

    // Rigid bodies: an L-shaped brick block and a spinning plank slab dropped on a slope.
    use papinvox_core::body::VoxelBody;
    use papinvox_core::glam::Quat;
    use papinvox_core::material::ids;
    let (px, pz) = (sx + 60 * r, sz + 40 * r);
    // body shapes are laid out in 10 cm blocks of r³ cells
    let expand = |cells: Vec<(IVec3, u16)>| -> Vec<(IVec3, u16)> {
        cells.into_iter().flat_map(|(c, m)| (0..r * r * r).map(move |i| (c * r + IVec3::new(i % r, (i / r) % r, i / (r * r)), m))).collect()
    };
    let (gh, _) = papinvox_core::gen::column(&app.demo.params, px, pz);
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
        Quat::from_euler(papinvox_core::glam::EulerRot::XYZ, 0.3, 0.6, 0.2),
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
        "sim: worst tick {} us, phase maxima in us (edit {} / support {} / water {} / rigid {} / streaming {})",
        app.e.sim.counters.max_tick_us,
        app.e.sim.counters.max_edit_us,
        app.e.sim.counters.max_support_us,
        app.e.sim.counters.max_water_us,
        app.e.sim.counters.max_rigid_us,
        app.e.sim.counters.max_stream_us
    );
    // Checkpoint of the end state (crater, tower, cut bridge, bodies, water)
    let t = Instant::now();
    let bytes = papinvox_core::save::write_checkpoint(&app.e.sim, &app.demo.params);
    let write_ms = t.elapsed().as_secs_f64() * 1e3;
    let path = out_dir.join("checkpoint.vxs");
    let t = Instant::now();
    papinvox_core::save::write_atomic(&path, &bytes).expect("checkpoint write");
    let disk_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (back, info) = papinvox_core::save::read_checkpoint(&std::fs::read(&path).unwrap()).expect("checkpoint read");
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
        let sz = papinvox_core::gen::stream_center_z(&app.demo.params, sx);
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
    // the F5 / F9 path (saves/quick.vxs)
    let before = app.e.sim.digest();
    let saved = app.e.save_to(&app.demo, CHECKPOINT_PATH);
    app.e.status = match app.e.load_from(&mut app.demo, CHECKPOINT_PATH) {
        Ok(info) => format!("saved {saved:?} B, loaded: {} chunks generated, {} fresh", info.generated, info.fresh.len()),
        Err(err) => err,
    };
    // loading updated only the chunks that did not come from the running world:
    // the GPU grid must still show the loaded world everywhere
    let size = app.e.grid().size_cells();
    let mut rng = papinvox_core::rng::Rng::new(9);
    let bad = (0..300_000)
        .filter(|_| {
            let c = IVec3::new((rng.next_u32() % size.x as u32) as i32, (rng.next_u32() % size.y as u32) as i32, (rng.next_u32() % size.z as u32) as i32);
            app.e.grid().material_local(c) != app.e.sim.world.material(c)
        })
        .count();
    println!("F5/F9: {} | digest equal: {} | GPU grid cells differing from the world: {bad} of 300000", app.e.status, app.e.sim.digest() == before);
    // Acceptance scene: dam opens, post is cut, the plank drifts to the basin
    use papinvox_core::scenario::{acceptance_commands, water_in, CUT_TICK};
    let mut acc = App::with_params(GenParams::acceptance(r));
    for c in acceptance_commands(r) {
        acc.e.sim.submit_timed(c);
    }
    renderer = Renderer::new(&device, &queue, fmt, acc.e.grid(), (1280, 720));
    let cam = acceptance_camera(r);
    take(&mut acc, &mut renderer, "10_kabul_baslangic", cam.clone(), 0);
    let layout = papinvox_core::gen::AcceptanceLayout::at_res(r);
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
        acc.e.sim.bodies.first().map(|b| (b.com_world().x - x0) * papinvox_core::body::cell_m()).unwrap_or(0.0),
        water_in(&acc.e.sim, layout.basin),
        acc.e.sim.water.total,
        acc.e.sim.water.initial,
        acc.e.sim.tick,
        acc.e.sim.counters.max_tick_us
    );
}
