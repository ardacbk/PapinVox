//! What the renderer makes of the world, on the GPU where there is one.

use papinvox_app::prelude::*;

use crate::{dm, dmf, floor, S};

/// The tests that draw take turns on the GPU: with several of them
/// rendering at once in this process, the Windows driver crashed the test
/// binary now and then (access violation, about 1 run in 15; never with
/// the drawing tests left out).
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_turn() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// Call it holding [`gpu_turn`], and keep the turn while the renderer lives.
fn render_test_world(world: World, size: (u32, u32)) -> Option<papinvox_app::Offscreen> {
    let mut engine = Engine::new(world).unwrap();
    match papinvox_app::Offscreen::new(&mut engine, size, &papinvox_app::Config { render_scale: 1.0, ..Default::default() }) {
        Ok(off) => Some(off),
        Err(e) if e == "no GPU adapter" => {
            eprintln!("render test skipped: {e}");
            None
        }
        Err(e) => panic!("offscreen renderer: {e}"),
    }
}

fn capture_view(off: &mut papinvox_app::Offscreen, camera: &Camera, sun_dir: Vec3, grass: bool, shadows: bool) -> Vec<u8> {
    capture(off, camera, papinvox_render::FrameSettings { grass, shadows, ..plain(sun_dir) })
}

/// The land and the light alone, with the sun in `sun_dir`.
fn plain(sun_dir: Vec3) -> papinvox_render::FrameSettings {
    papinvox_render::FrameSettings { sun_dir: sun_dir.normalize(), clouds: 0.0, taa: false, bloom: false, shafts: false, sway: 0.0, ..Default::default() }
}

fn capture(off: &mut papinvox_app::Offscreen, camera: &Camera, s: papinvox_render::FrameSettings) -> Vec<u8> {
    let view = off.texture().create_view(&Default::default());
    let (w, h) = off.gfx.size;
    off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, camera, w as f32 / h as f32, &s, 0);
    off.read_rgba()
}

/// Frames drawn as fast as they can be, with nothing to hold them back but
/// the graphics card, do not pile up before it.
#[test]
fn frames_off_screen_wait_for_the_graphics_card() {
    let mut world = World::with_chunks(IVec3::new(8, 2, 8));
    world.fill_box(IVec3::ZERO, IVec3::new(512, 20, 512), ids::GRASS);
    let mut e = Engine::new(world).unwrap();
    e.camera = Camera::look_at(Vec3::new(20., 60., 20.), Vec3::new(256., 20., 256.), 70.);
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut e, (1280, 720), &papinvox_app::Config { render_scale: 1.0, ..Default::default() }) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("offscreen renderer: {err}"),
    };
    let most = (0..90).map(|_| {
        off.draw_frame(&mut e, &mut (), 0., 0.);
        off.gfx.under_way()
    });
    let most = most.max().unwrap();
    assert!(most <= 2, "{most} frames waited at once");
}

#[test]
fn body_depth_limits_the_land_without_hiding_a_nearer_wall() {
    use papinvox_core::{body::VoxelBody, glam::Quat};
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::new(8, 8, 36), IVec3::new(56, 56, 38), ids::STONE);
    let mut e = Engine::new(world).unwrap();
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut e, (64, 64), &Default::default()) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("offscreen renderer: {err}"),
    };
    let cells: Vec<_> = (0..256).map(|i| (IVec3::new(i % 16, i / 16, 0), ids::GLOW)).collect();
    let body = VoxelBody::from_local(1, IVec3::new(16, 16, 1), &cells, Vec3::ZERO, Quat::IDENTITY);
    let upload = e.grid_mut().set_bodies(&[body]).unwrap();
    let g = &mut off.gfx;
    g.renderer.apply_upload(&g.device, &g.queue, e.grid(), &upload);
    let camera = Camera::look_at(Vec3::new(32., 32., 4.), Vec3::new(32., 32., 36.), 55.);
    let mut sample = |z| {
        let g = &mut off.gfx;
        g.renderer.set_body_poses(&g.device, &g.queue, e.grid(), &[(Vec3::new(24., 24., z), Quat::IDENTITY)]);
        let pixels = capture_view(&mut off, &camera, Vec3::new(0., 1., -1.), false, false);
        let i = (35 * 64 + 35) * 4;
        pixels[i..i + 3].to_vec()
    };
    // (the first frames of a renderer still gather the daylight)
    for _ in 0..4 {
        sample(48.);
    }
    let wall = sample(48.);
    assert_ne!(sample(16.), wall);
    assert_eq!(sample(36.), wall, "the wall wins a tie");
    assert_eq!(sample(40.), wall);
}

/// Only the tiles of the picture whose beam meets a body look for one: each
/// is there all the same, near or far, large or a few pixels wide, in the
/// middle of a tile or on the border of several.
#[test]
fn bodies_show_all_over_the_picture() {
    use papinvox_core::{body::VoxelBody, glam::Quat};
    let mut world = World::with_chunks(IVec3::splat(8));
    world.fill_box(IVec3::new(0, 0, 250), IVec3::new(256, 256, 256), ids::STONE);
    let mut e = Engine::new(world).unwrap();
    let _turn = gpu_turn();
    let size = (1088, 612);
    let mut off = match papinvox_app::Offscreen::new(&mut e, size, &papinvox_app::Config { render_scale: 1.0, ..Default::default() }) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("offscreen renderer: {err}"),
    };
    let eye = Vec3::new(128.0, 128.0, 10.0);
    let camera = Camera::look_at(eye, eye + Vec3::Z, 60.0);
    let (forward, right, up) = camera.basis();
    let half = 30f32.to_radians().tan();
    // pixels, and how far off a body stands there
    let places: Vec<([usize; 2], f32)> =
        (0..60).map(|k| ([60 + k % 10 * 107 + k / 10 % 3, 50 + k / 10 * 102 + k % 8], [8.0, 25.0, 70.0, 160.0, 230.0][k % 5])).collect();
    let bodies: Vec<_> = places
        .iter()
        .zip(1..)
        .map(|(&(_, far), id)| {
            let across = if far < 10.0 { 1 } else { 2 };
            let cells: Vec<_> = (0..across * across * across).map(|i| (IVec3::new(i % across, i / across % across, i / across / across), ids::GLOW)).collect();
            VoxelBody::from_local(id, IVec3::splat(across), &cells, Vec3::ZERO, Quat::IDENTITY)
        })
        .collect();
    let mut picture = |shown: bool| {
        let g = &mut off.gfx;
        if let Some(upload) = e.grid_mut().set_bodies(if shown { &bodies } else { &[] }) {
            g.renderer.apply_upload(&g.device, &g.queue, e.grid(), &upload);
        }
        let poses: Vec<_> = places
            .iter()
            .zip(&bodies)
            .map(|(&([x, y], far), b)| {
                let (x, y) = ((x as f32 + 0.5) / size.0 as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / size.1 as f32 * 2.0);
                let way = forward + right * x * half * size.0 as f32 / size.1 as f32 + up * y * half;
                (eye + way * far - b.dims.as_vec3() * 0.5, Quat::IDENTITY)
            })
            .collect();
        g.renderer.set_body_poses(&g.device, &g.queue, e.grid(), if shown { &poses } else { &[] });
        // (the first frames of a renderer still gather the daylight)
        (0..6).map(|_| capture_view(&mut off, &camera, Vec3::new(0.0, 1.0, -1.0), false, false)).last().unwrap()
    };
    let (without, with) = (picture(false), picture(true));
    for (at, far) in places {
        let i = 4 * (at[0] + at[1] * size.0 as usize);
        let off = (0..3).map(|c| with[i + c].abs_diff(without[i + c])).max().unwrap();
        assert!(off > 20, "nothing shows {far} cells off at {at:?}: {:?} and {:?}", &with[i..i + 3], &without[i..i + 3]);
    }
}

#[test]
fn air_separates_distant_silhouettes_from_near_ones() {
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::ZERO, IVec3::new(32, 64, 2), ids::CHAR);
    world.fill_box(IVec3::new(32, 0, 0), IVec3::new(64, 64, 2), ids::SNOW);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (64, 64)) else { return };
    let mut samples = |distance: f32| {
        let eye = Vec3::new(32.0, 32.0, -distance);
        // Frame the same two faces at both distances.
        let fov = 2.0 * (26.0 / distance).atan().to_degrees();
        let camera = Camera::look_at(eye, eye + Vec3::Z, fov);
        let image = capture_view(&mut off, &camera, Vec3::new(0.1, 0.8, -0.6), false, false);
        let region = |x: usize| {
            let mut sum = Vec3::ZERO;
            for y in 24..40 {
                for dx in 0..8 {
                    let i = 4 * (x + dx + 64 * y);
                    sum += Vec3::new(image[i] as f32, image[i + 1] as f32, image[i + 2] as f32);
                }
            }
            sum / 128.0
        };
        let (a, b) = (region(12), region(44));
        if a.y < b.y {
            (a, b)
        } else {
            (b, a)
        }
    };
    let (dark, light) = samples(55.0);
    let (far_dark, far_light) = samples(80_000.0);
    assert!(far_dark.z > dark.z + 20.0 && far_dark.z > far_dark.x);
    assert!(far_light.y - far_dark.y < 0.75 * (light.y - dark.y));
}

#[test]
fn highlighted_floor_cells_are_the_cells_removed_by_the_equipped_brush() {
    let size = (128, 128);
    let mut initial = floor();
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut initial, size, &Default::default()) {
        Ok(off) => off,
        Err(e) if e == "no GPU adapter" => return,
        Err(e) => panic!("offscreen renderer: {e}"),
    };
    let view = off.texture().create_view(&Default::default());
    for cube in [false, true] {
        let mut e = floor();
        e.controls.movement = false;
        e.controls.brush = 4;
        e.controls.cube_brush = cube;
        e.input.captured = true;
        e.camera = Camera::look_at(Vec3::new(40.5, 64.0, 40.0), Vec3::new(40.5, 40.0, 40.5), 55.0);
        e.frame(&mut (), 0.0);
        let mut settings = papinvox_render::FrameSettings {
            selected: e.settings.selected,
            brush_radius: e.settings.brush_radius,
            cube_brush: e.settings.cube_brush,
            shadows: false,
            ao: false,
            grass: false,
            clouds: 0.0,
            shafts: false,
            bloom: false,
            far_filter: false,
            taa: false,
            ..Default::default()
        };
        let mut draw = |settings: &papinvox_render::FrameSettings| {
            off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &e.camera, 1.0, settings, 0);
            off.read_rgba()
        };
        // (the first frames after a world came in still gather the daylight)
        for _ in 0..4 {
            draw(&settings);
        }
        let preview = draw(&settings);
        settings.selected = None;
        let ground = draw(&settings);
        e.mouse(&mut (), MouseButton::Left, true);
        e.step(&mut ());
        let (forward, right, up) = e.camera.basis();
        for z in 34..=46 {
            for x in 34..=46 {
                let q = Vec3::new(x as f32 + 0.5, 40.0, z as f32 + 0.5) - e.camera.pos;
                let half = q.dot(forward) * (e.camera.fov_y * 0.5).tan();
                let px = ((1.0 + q.dot(right) / half) * 64.0) as usize;
                let py = ((1.0 - q.dot(up) / half) * 64.0) as usize;
                let i = 4 * (py * 128 + px);
                let highlighted = preview[i..i + 3] != ground[i..i + 3];
                let removed = e.sim.world.material(IVec3::new(x, 39, z)) == AIR;
                assert_eq!(highlighted, removed, "cube={cube}, floor cell ({x}, {z})");
            }
        }
    }
}

#[test]
fn an_exterior_crown_occludes_the_fine_world_behind_it() {
    use papinvox_core::lod::{Level, LevelSpec, Lod};
    use papinvox_core::raycast::GpuGrid;

    let size = (96, 96);
    let mut fine = World::with_chunks(IVec3::splat(2));
    fine.fill_box(IVec3::ZERO, IVec3::new(2, 64, 64), ids::LEAVES_PINK);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(fine, size) else { return };
    let spec = LevelSpec { origin: IVec3::new(-32, 0, 0), dims: IVec3::splat(64), shift: 1 };
    let mut world = World::new();
    world.fill_box(IVec3::new(-8, 0, 0), IVec3::new(-6, 32, 32), ids::LEAVES);
    let grid = GpuGrid::from_world(&world, spec.origin / 8, spec.dims / 8);
    let levels = Lod { levels: vec![Level { spec, world, grid }] };
    let view = off.texture().create_view(&Default::default());
    let eye = Vec3::new(-24.0, 32.0, 32.0);
    let cam = Camera::look_at(eye, eye + Vec3::X, 60.0);
    for lod in [false, true] {
        off.gfx.renderer.set_lod(&off.gfx.device, &off.gfx.queue, lod.then_some(&levels));
        let settings = papinvox_render::FrameSettings {
            debug_mode: 4,
            grass: false,
            bloom: false,
            shadows: false,
            ao: false,
            clouds: 0.0,
            shafts: false,
            taa: false,
            ..Default::default()
        };
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &cam, 1.0, &settings, 0);
        let pixels = off.read_rgba();
        for y in 30..66 {
            for x in 30..66 {
                let i = 4 * (x + 96 * y);
                let (r, g) = (pixels[i], pixels[i + 1]);
                assert_eq!(g > r, lod, "pixel ({x},{y}), LOD={lod}: {r} red, {g} green");
            }
        }
    }
}

#[test]
fn the_near_land_is_drawn_past_the_grid_and_swapped_whole() {
    use papinvox_core::lod::{Level, LevelSpec};
    use papinvox_core::raycast::GpuGrid;

    let size = (96, 96);
    let mut fine = World::with_chunks(IVec3::splat(2));
    fine.fill_box(IVec3::ZERO, IVec3::new(2, 64, 64), ids::LEAVES_PINK);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(fine, size) else { return };
    // the far land in fine cells, past the grid's low x side
    let spec = LevelSpec { origin: IVec3::new(-64, 0, 0), dims: IVec3::splat(64), shift: 0 };
    let mut world = World::new();
    world.fill_box(IVec3::new(-8, 0, 0), IVec3::new(-6, 64, 64), ids::LEAVES);
    let grid = GpuGrid::from_world(&world, spec.origin / 8, spec.dims / 8);
    let near = Level { spec, world, grid };
    let view = off.texture().create_view(&Default::default());
    let eye = Vec3::new(-24.0, 32.0, 32.0);
    let cam = Camera::look_at(eye, eye + Vec3::X, 60.0);
    let settings = papinvox_render::FrameSettings {
        debug_mode: 4,
        grass: false,
        bloom: false,
        shadows: false,
        ao: false,
        clouds: 0.0,
        shafts: false,
        taa: false,
        ..Default::default()
    };
    let green = |off: &mut papinvox_app::Offscreen| {
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &cam, 1.0, &settings, 0);
        let pixels = off.read_rgba();
        let i = 4 * (48 + 96 * 48);
        pixels[i + 1] > pixels[i]
    };
    let (device, queue) = (&off.gfx.device, &off.gfx.queue);
    off.gfx.renderer.stage_near(device, Some(&near));
    // half sent: the grid behind it still shows
    assert!(off.gfx.renderer.upload_near(queue, &near, 64));
    assert!(!green(&mut off), "near land drawn before it was all sent");
    let queue = &off.gfx.queue;
    while off.gfx.renderer.upload_near(queue, &near, 64) {}
    assert!(green(&mut off), "the near land hides the grid behind it");
    let (device, queue) = (&off.gfx.device, &off.gfx.queue);
    off.gfx.renderer.set_near(device, queue, None);
    assert!(!green(&mut off), "dropped");
}

#[test]
fn staged_levels_appear_only_once_fully_sent() {
    use papinvox_core::lod::{Level, LevelSpec, Lod};
    use papinvox_core::raycast::GpuGrid;

    let size = (96, 96);
    let mut fine = World::with_chunks(IVec3::splat(2));
    fine.fill_box(IVec3::ZERO, IVec3::new(2, 64, 64), ids::LEAVES_PINK);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(fine, size) else { return };
    let spec = LevelSpec { origin: IVec3::new(-32, 0, 0), dims: IVec3::splat(64), shift: 1 };
    let mut world = World::new();
    world.fill_box(IVec3::new(-8, 0, 0), IVec3::new(-6, 32, 32), ids::LEAVES);
    let grid = GpuGrid::from_world(&world, spec.origin / 8, spec.dims / 8);
    let lod = Lod { levels: vec![Level { spec, world, grid }] };
    let view = off.texture().create_view(&Default::default());
    let eye = Vec3::new(-24.0, 32.0, 32.0);
    let cam = Camera::look_at(eye, eye + Vec3::X, 60.0);
    let settings = papinvox_render::FrameSettings {
        debug_mode: 4,
        grass: false,
        bloom: false,
        shadows: false,
        ao: false,
        clouds: 0.0,
        shafts: false,
        taa: false,
        ..Default::default()
    };
    let (device, queue) = (&off.gfx.device, &off.gfx.queue);
    off.gfx.renderer.set_lod(device, queue, None);
    off.gfx.renderer.stage_lod(device, &lod);
    let mut slices = 0;
    // a few words a frame: the crown must not show half sent
    while off.gfx.renderer.upload_lod(queue, &lod, 16) {
        slices += 1;
        if slices % 8 == 1 {
            off.gfx.renderer.render(device, queue, &view, &cam, 1.0, &settings, 0);
            let pixels = off.read_rgba();
            let i = 4 * (48 + 96 * 48);
            assert!(pixels[i] > pixels[i + 1], "levels drawn after {slices} slices");
        }
    }
    assert!(slices > 2, "{slices} slices");
    off.gfx.renderer.render(device, queue, &view, &cam, 1.0, &settings, 0);
    let pixels = off.read_rgba();
    for y in 30..66 {
        for x in 30..66 {
            let i = 4 * (x + 96 * y);
            assert!(pixels[i + 1] > pixels[i], "pixel ({x},{y}) not from the sent levels");
        }
    }
}

#[test]
fn moving_past_a_crown_does_not_change_level_from_frame_noise() {
    use papinvox_core::lod::{Level, LevelSpec, Lod};
    use papinvox_core::raycast::GpuGrid;

    let size = (96, 96);
    let mut fine = World::with_chunks(IVec3::new(4, 2, 2));
    fine.fill_box(IVec3::new(68, 0, 0), IVec3::new(70, 64, 64), ids::LEAVES_PINK);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(fine, size) else { return };
    let spec = LevelSpec { origin: IVec3::ZERO, dims: IVec3::splat(64), shift: 1 };
    // Distinct colours expose any switch in the middle of a flat surface.
    let mut world = World::new();
    world.fill_box(IVec3::new(34, 0, 0), IVec3::new(35, 32, 32), ids::LEAVES);
    let grid = GpuGrid::from_world(&world, IVec3::ZERO, spec.dims / 8);
    let view = off.texture().create_view(&Default::default());
    off.gfx.renderer.set_lod(&off.gfx.device, &off.gfx.queue, Some(&Lod { levels: vec![Level { spec, world, grid }] }));
    let settings = papinvox_render::FrameSettings {
        taa: true,
        shadows: false,
        ao: false,
        clouds: 0.0,
        shafts: false,
        grass: false,
        bloom: false,
        sway: 0.0,
        ..Default::default()
    };
    for frame in 0..16 {
        let eye = Vec3::new(4.0, 32.0, 31.0 + frame as f32 * 0.12);
        let cam = Camera::look_at(eye, eye + Vec3::X, 60.0);
        // Inspect each jittered sample without mixing in the previous one.
        off.gfx.renderer.reset_history();
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &cam, 1.0, &settings, frame);
        let pixels = off.read_rgba();
        for y in 42..54 {
            for x in 42..54 {
                let i = 4 * (96 * y + x);
                assert!(pixels[i] > pixels[i + 1], "coarse crown flashed at ({x},{y}) on frame {frame}");
            }
        }
    }
}

#[test]
fn stationary_taa_preserves_pixel_wide_detail_across_a_render_scale_change() {
    let mut world = World::with_chunks(IVec3::new(4, 2, 2));
    for x in 0..128 {
        let material = if x % 2 == 0 { ids::SAND } else { ids::BARK_PINE };
        world.fill_box(IVec3::new(x, 0, 32), IVec3::new(x + 1, 64, 33), material);
    }
    let size = (160, 96);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, size) else { return };
    let camera = Camera::look_at(Vec3::new(64.0, 32.0, -16.0), Vec3::new(64.0, 32.0, 32.0), 90.0);
    let view = off.texture().create_view(&Default::default());
    let mut settings = papinvox_render::FrameSettings {
        shadows: false,
        ao: false,
        grass: false,
        clouds: 0.0,
        shafts: false,
        bloom: false,
        far_filter: false,
        taa: false,
        ..Default::default()
    };
    // At this distance each column projects to exactly one output pixel.
    let contrast = |off: &papinvox_app::Offscreen| {
        let image = off.read_rgba();
        let mut sum = 0u32;
        for y in 32..64 {
            for x in 32..63 {
                let i = (y * size.0 as usize + x) * 4;
                sum += u32::from(image[i].abs_diff(image[i + 4]));
            }
        }
        sum as f32 / (32.0 * 31.0)
    };
    let draw = |off: &mut papinvox_app::Offscreen, settings: &papinvox_render::FrameSettings, frame| {
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &camera, size.0 as f32 / size.1 as f32, settings, frame);
    };
    draw(&mut off, &settings, 0);
    let reference = contrast(&off);
    settings.taa = true;
    for frame in 0..24 {
        draw(&mut off, &settings, frame);
    }
    let native = contrast(&off);
    off.gfx.renderer.render_scale = 0.75;
    off.gfx.renderer.resize(&off.gfx.device, size);
    draw(&mut off, &settings, 24);
    let scaled = contrast(&off);
    eprintln!("pixel-wide stripe contrast: reference {reference:.1}, native TAA {native:.1}, first scaled frame {scaled:.1}");
    assert!(reference > 30.0 && native > 0.85 * reference);
    assert!(scaled > 0.65 * reference);
}

#[test]
fn sun_shafts_hold_still_without_temporal_accumulation() {
    let mut world = World::with_chunks(dm(4, 2, 5));
    world.fill_box(IVec3::ZERO, dm(128, 4, 160), ids::SAND);
    for x in (0..128).step_by(12) {
        world.fill_box(dm(x, 25, 24), dm(x + 5, 27, 112), ids::PLANKS);
    }
    let size = (128, 80);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, size) else { return };
    let camera = Camera::look_at(dmf(64.0, 14.0, 12.0), dmf(64.0, 10.0, 120.0), 60.0);
    let view = off.texture().create_view(&Default::default());
    let capture = |off: &mut papinvox_app::Offscreen, frame, shafts| {
        let s = papinvox_render::FrameSettings {
            sun_dir: Vec3::new(0.16, 0.26, 1.0).normalize(),
            shadows: true,
            shafts,
            grass: false,
            clouds: 0.0,
            taa: false,
            bloom: false,
            ..Default::default()
        };
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &camera, size.0 as f32 / size.1 as f32, &s, frame);
        off.read_rgba()
    };
    let first = capture(&mut off, 0, true);
    let next = capture(&mut off, 1, true);
    let clear = capture(&mut off, 1, false);
    let changed_pixels = |image: &[u8]| first.chunks_exact(4).zip(image.chunks_exact(4)).filter(|(a, b)| a != b).count();
    let flicker = changed_pixels(&next);
    let visible = changed_pixels(&clear);
    eprintln!("static shaft scene: {flicker} pixels changed between frames, shafts visible on {visible}");
    assert!(visible > 100);
    assert_eq!(flicker, 0);
}

#[test]
fn open_land_stays_clear_with_the_sun_ahead() {
    let mut world = World::with_chunks(dm(4, 2, 5));
    world.fill_box(IVec3::ZERO, dm(128, 4, 160), ids::CHAR);
    let size = (128, 80);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, size) else { return };
    let camera = Camera::look_at(dmf(64.0, 20.0, 4.0), dmf(64.0, 14.0, 120.0), 60.0);
    let view = off.texture().create_view(&Default::default());
    let mut capture = |shafts| {
        let s = papinvox_render::FrameSettings {
            sun_dir: Vec3::new(0.05, 0.26, 1.0).normalize(),
            shafts,
            grass: false,
            clouds: 0.0,
            taa: false,
            bloom: false,
            ..Default::default()
        };
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &camera, size.0 as f32 / size.1 as f32, &s, 0);
        off.read_rgba()
    };
    let (hazy, clear) = (capture(true), capture(false));
    // (the floor ends in a cliff, whose own shade may hold a little haze)
    let veil = hazy.iter().zip(&clear).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / hazy.len() as f64;
    eprintln!("{veil:.3}/255 of haze over open land");
    assert!(veil < 0.2, "the sun puts a veil of {veil:.1}/255 over open land");
}

#[test]
fn sealing_a_room_cuts_skylight_but_glowing_stone_lights_the_floor() {
    let mut world = World::with_chunks(dm(2, 2, 2));
    world.fill_box(dm(2, 2, 2), dm(54, 54, 54), ids::STONE);
    world.fill_box(dm(4, 4, 4), dm(52, 55, 52), AIR);
    let mut engine = Engine::new(world).unwrap();
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut engine, (96, 64), &Default::default()) {
        Ok(off) => off,
        Err(e) if e == "no GPU adapter" => return,
        Err(e) => panic!("{e}"),
    };
    engine.camera = Camera::look_at(dmf(28.5, 19.0, 15.0), dmf(28.5, 4.0, 30.0), 50.0);
    engine.settings =
        papinvox_render::FrameSettings { sun_dir: Vec3::Y, clouds: 0.0, taa: false, shafts: false, bloom: false, grass: false, ..Default::default() };
    let mut floor_light = |engine: &mut Engine| {
        let view = off.texture().create_view(&Default::default());
        // (daylight finds its new way in within a second or so)
        for _ in 0..240 {
            off.gfx.draw(engine, 1.0, 0, &view);
        }
        let pixels = off.read_rgba();
        let mut total = 0;
        for y in 35..41 {
            for x in 49..55 {
                let i = (96 * y + x) * 4;
                total += pixels[i..i + 3].iter().map(|&v| u32::from(v)).sum::<u32>();
            }
        }
        total / 108
    };
    let open = floor_light(&mut engine);
    engine.edit(EditShape::Box { min: dm(4, 49, 4), max: dm(52, 50, 52) }, ids::LEAVES);
    engine.step(&mut ());
    let canopy = floor_light(&mut engine);
    engine.edit(EditShape::Box { min: dm(2, 52, 2), max: dm(54, 54, 54) }, ids::STONE);
    engine.step(&mut ());
    let sealed = floor_light(&mut engine);
    let door = EditShape::Box { min: dm(2, 4, 17), max: dm(4, 20, 40) };
    engine.edit(door, AIR);
    engine.step(&mut ());
    let doorway = floor_light(&mut engine);
    engine.edit(door, ids::STONE);
    engine.step(&mut ());
    assert_eq!(floor_light(&mut engine), sealed);
    engine.edit(EditShape::Box { min: dm(32, 4, 28), max: dm(35, 9, 32) }, ids::GLOW);
    engine.step(&mut ());
    let lamp = floor_light(&mut engine);
    eprintln!("floor RGB mean with bloom off: open {open}, canopy {canopy}, doorway {doorway}, sealed {sealed}, glowing stone {lamp}");
    // shut in, next to nothing is left to see by
    assert!((1..=14).contains(&sealed) && doorway > sealed + 15 && doorway < open && lamp > sealed + 10);
    // (the display grade sinks the shade towards deep tones: a canopy's
    // floor stays over three times as bright as a sealed room's)
    assert!(canopy > sealed + 25 && canopy > 3 * sealed && canopy < open, "foliage transmits sky fill and casts a direct sun shadow");
}

#[test]
fn wind_keeps_a_single_layer_of_leaves_connected() {
    let mut world = World::with_chunks(IVec3::splat(2));
    world.fill_box(IVec3::new(4, 4, 42), IVec3::new(60, 60, 43), ids::LEAVES);
    let (w, h) = (483, 363);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (w, h)) else { return };
    let camera = Camera::look_at(Vec3::new(32.5, 32.5, -34.0), Vec3::new(32.5, 32.5, 42.0), 45.0);
    let mut silhouettes = Vec::new();
    for time in [0.0, 0.8, 2.4] {
        // The depth view draws hit surfaces grey. Any blue sky here is a
        // gap through the interior of the sheet, away from its silhouette.
        let s = papinvox_render::FrameSettings { debug_mode: 3, time, sway: 1.0, taa: false, bloom: false, clouds: 0.0, ..Default::default() };
        let view = off.texture().create_view(&Default::default());
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &camera, w as f32 / h as f32, &s, 0);
        let rgba = off.read_rgba();
        let sky: Vec<_> = rgba.chunks_exact(4).map(|p| p[2].saturating_sub(p[0]) > 15).collect();
        let holes = (51..312).map(|y| sky[y * w as usize + 105..y * w as usize + 378].iter().filter(|&&s| s).count()).sum::<usize>();
        assert_eq!(holes, 0, "sky pixels through touching leaves at {time} seconds");
        silhouettes.push(sky);
    }
    assert!(silhouettes.windows(2).any(|pair| pair[0] != pair[1]), "the outer edge still moves in the wind");
}

#[test]
fn suspended_turf_keeps_blades_on_the_ground_below() {
    let mut world = World::with_chunks(dm(3, 2, 3));
    world.fill_box(dm(0, 4, 0), dm(96, 5, 96), ids::GRASS);
    world.fill_box(dm(0, 22, 0), dm(96, 46, 96), ids::GRASS);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (256, 144)) else { return };
    let camera = Camera::look_at(dmf(45.0, 11.0, 24.0), dmf(45.0, 5.0, 44.0), 44.0);
    let bare = capture_view(&mut off, &camera, Vec3::Y, false, false);
    let grass = capture_view(&mut off, &camera, Vec3::Y, true, false);
    let changed = bare.chunks_exact(4).zip(grass.chunks_exact(4)).skip(256 * 72).filter(|(a, b)| a != b).count();
    assert!(changed > 100, "only {changed} blade pixels below suspended turf");
}

#[test]
fn distant_grass_obeys_the_shadow_switch() {
    let mut world = World::with_chunks(dm(3, 2, 6));
    // An isolated strip 13.5 m from the eye, with a wall blocking sunlight
    // from the right. Blade tips stand against the sky beyond the strip.
    world.fill_box(dm(25, 0, 145), dm(70, 6, 164), ids::GRASS);
    world.fill_box(dm(74, 0, 100), dm(76, 50, 170), ids::STONE);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (512, 256)) else { return };
    let camera = Camera::look_at(dmf(48.0, 6.5, 10.0), dmf(48.0, 6.5, 150.0), 25.0);
    let mut capture = |grass, shadows| capture_view(&mut off, &camera, dmf(1.0, 0.45, -0.2), grass, shadows);
    let ground = capture(false, true);
    let ground_lit = capture(false, false);
    let blades = capture(true, true);
    let blades_lit = capture(true, false);
    let visible = (0..blades.len())
        .step_by(4)
        .filter(|&i| {
            let px = i..i + 3;
            ground[px.clone()] == ground_lit[px.clone()]
                && blades[px.clone()] != ground[px.clone()]
                && blades_lit[px.clone()] != ground_lit[px.clone()]
                && blades[px.clone()] != blades_lit[px]
        })
        .count();
    assert!(visible >= 8, "{visible} distant blade pixels responded to shadows");
}

#[test]
fn a_forked_branch_casts_stable_shadows_on_ground_and_grass() {
    let mut world = World::with_chunks(dm(4, 3, 5));
    world.fill_box(IVec3::ZERO, dm(128, 5, 160), ids::GRASS);
    // The branch is beside the camera. Only its projected fork is in view.
    for z in 64..120 {
        let x = 100 + (z - 90) / 4;
        world.fill_box(dm(x, 35, z), dm(x + 2, 37, z + 1), ids::LOG);
        if z > 85 {
            let x = 99 - (z - 85) / 2;
            world.fill_box(dm(x, 35, z), dm(x + 2, 36, z + 1), ids::LOG);
        }
    }
    let size = (160, 128);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, size) else { return };
    let cam = Camera::look_at(dmf(53.0, 66.0, 91.0), dmf(53.0, 5.0, 94.0), 32.0);
    let view = off.texture().create_view(&Default::default());
    let mut s = papinvox_render::FrameSettings {
        sun_dir: Vec3::new(1.0, 0.65, 0.0).normalize(),
        ao: false,
        clouds: 0.0,
        shafts: false,
        bloom: false,
        sway: 0.0,
        dt: 0.0,
        ..Default::default()
    };
    let draw = |off: &mut papinvox_app::Offscreen, s: &papinvox_render::FrameSettings, f| {
        off.gfx.renderer.render(&off.gfx.device, &off.gfx.queue, &view, &cam, size.0 as f32 / size.1 as f32, s, f);
    };
    for grass in [false, true] {
        s.grass = grass;
        s.shadows = false;
        s.taa = false;
        draw(&mut off, &s, 0);
        let lit = off.read_rgba();
        s.shadows = true;
        draw(&mut off, &s, 0);
        let shaded = off.read_rgba();
        let dark: Vec<_> = (0..lit.len()).step_by(4).map(|i| lit[i].saturating_sub(shaded[i]) > 20).collect();
        let mut edges = Vec::new();
        let width = size.0 as usize;
        for y in 2..size.1 as usize - 2 {
            for x in 2..width - 2 {
                let i = y * width + x;
                if dark[i - 1] != dark[i + 1] || dark[i - width] != dark[i + width] {
                    edges.push(i * 4);
                }
            }
        }
        assert!(edges.len() > 100 && dark.iter().filter(|&&v| v).count() > 500, "the fork must remain visible");
        s.taa = true;
        for f in 0..24 {
            draw(&mut off, &s, f);
        }
        let mut last = off.read_rgba();
        let mut change = 0u64;
        for f in 24..40 {
            draw(&mut off, &s, f);
            let next = off.read_rgba();
            change += edges.iter().map(|&i| u64::from(last[i].abs_diff(next[i]))).sum::<u64>();
            last = next;
        }
        let mean = change as f32 / (16 * edges.len()) as f32;
        eprintln!("branch edges, grass {grass}: {} pixels, mean red-channel change {mean:.3}/255", edges.len());
        assert!(mean < 2.0);
    }
}

#[test]
fn a_thin_canopy_still_casts_a_shadow_when_a_cell_is_subpixel() {
    let mut world = World::with_chunks(dm(4, 2, 6));
    world.fill_box(IVec3::ZERO, dm(128, 8, 192), ids::STONE);
    world.fill_box(dm(64, 32, 128), dm(78, 33, 182), ids::PLANKS);
    let _turn = gpu_turn();
    let Some(mut off) = render_test_world(world, (128, 64)) else { return };
    let camera = Camera::look_at(dmf(48.0, 28.0, 10.0), dmf(48.0, 8.0, 155.0), 40.0);
    let sun = dmf(1.0, 1.0, 0.0);
    let lit = capture_view(&mut off, &camera, sun, false, false);
    let shaded = capture_view(&mut off, &camera, sun, false, true);
    let mut hits = 0;
    for y in 30..35 {
        for x in 59..69 {
            let i = (x + 128 * y) * 4;
            hits += usize::from(lit[i].saturating_sub(shaded[i]) > 15);
        }
    }
    assert!(hits >= 6, "only {hits} receiver pixels under the canopy showed its shadow");
}

#[test]
fn glowing_stone_past_the_box_lights_the_ground_there() {
    let params = GenParams { chunks: dm(4, 8, 10), trees: false, bridge: false, ..Default::default() };
    let far = papinvox_core::far::FarLand::new(&params).expect("a far land");
    let mut e = Engine::generate(params);
    let (x, z) = (-120.0 * S, 60.0 * S);
    let ground = far.ground_y(x, z);
    let eye = Vec3::new(x, ground + 40.0 * S, z);
    e.camera = Camera::look_at(eye, eye - Vec3::Y + Vec3::X * 0.01, 60.0);
    e.settings = papinvox_render::FrameSettings { sun_dir: -Vec3::Y, clouds: 0.0, taa: false, shafts: false, bloom: false, grass: false, ..Default::default() };
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut e, (96, 64), &Default::default()) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("{err}"),
    };
    e.wait_lod();
    assert!(e.near().is_some());
    let mut ground_light = |e: &mut Engine, frames: u32| {
        let view = off.texture().create_view(&Default::default());
        for f in 0..frames {
            off.gfx.draw(e, 1.0, f, &view);
        }
        let pixels = off.read_rgba();
        // a patch beside the middle, off the lamp itself
        let mut total = 0;
        for y in 28..36 {
            for x in 28..36 {
                let i = (96 * y + x) * 4;
                total += pixels[i..i + 3].iter().map(|&v| u32::from(v)).sum::<u32>();
            }
        }
        total / 192
    };
    // (the land past the box comes in over the first frames)
    let dark = ground_light(&mut e, 60);
    let at = Vec3::new(x, ground, z).as_ivec3();
    e.edit(EditShape::Box { min: at + dm(-3, 4, -3), max: at + dm(3, 10, 3) }, ids::GLOW);
    e.step(&mut ());
    assert_eq!(e.near().unwrap().world.material(at + dm(0, 6, 0)), ids::GLOW);
    let lit = ground_light(&mut e, 4);
    assert!(off.gfx.renderer.light_count() > 0);
    eprintln!("ground RGB mean at night past the box: {dark} dark, {lit} by glowing stone");
    assert!(lit > dark + 10, "{dark} -> {lit}");
}

/// Digging the far land past the box: the grass there is found again on
/// the next frame (it waited for the camera to move or for 4 s before).
#[test]
fn grass_past_the_box_follows_a_dig_at_once() {
    let params = GenParams { chunks: dm(4, 8, 10), trees: false, bridge: false, ..Default::default() };
    let far = papinvox_core::far::FarLand::new(&params).expect("a far land");
    let mut e = Engine::generate(params);
    let (x, z) = (-100.0 * S, 60.0 * S);
    let eye = Vec3::new(x, far.ground_y(x, z) + 15.0 * S, z);
    e.camera = Camera::look_at(eye, eye - Vec3::Y + Vec3::X * 0.01, 70.0);
    e.settings = papinvox_render::FrameSettings { grass: true, ..Default::default() };
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut e, (96, 64), &Default::default()) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("{err}"),
    };
    e.wait_lod();
    let view = off.texture().create_view(&Default::default());
    let mut f = 0;
    // settle: the land past the box has come in, and all its grass was found
    let scans = |off: &papinvox_app::Offscreen| off.gfx.renderer.grass.scanned;
    let mut quiet = 0;
    while quiet < 30 {
        let before = scans(&off);
        e.step(&mut ());
        off.gfx.draw(&mut e, 1.0, f, &view);
        f += 1;
        quiet = if scans(&off) == before { quiet + 1 } else { 0 };
        assert!(f < 600, "the grass is never done");
    }
    let h = e.pick(5.0).expect("the far land is picked");
    assert!(h.cell.x < 0, "{h:?}");
    let before = scans(&off);
    e.controls.brush = 3;
    e.use_tool(true);
    e.step(&mut ());
    assert_eq!(e.near().unwrap().world.material(h.cell), AIR, "dug");
    let mut frames = 0;
    while scans(&off) == before && frames < 300 {
        off.gfx.draw(&mut e, 1.0, f, &view);
        f += 1;
        frames += 1;
    }
    eprintln!("grass past the box found again {frames} frames after a dig");
    assert!(frames <= 1, "the grass waited {frames} frames");
    // Water flowing alone finds it again now and then, a tile of it (80 cm)
    // twice a second, not every few frames. The water runs over some thirty.
    let at = h.cell + dm(6, 10, 6);
    e.edit(EditShape::Box { min: at, max: at + dm(8, 8, 8) }, ids::WATER);
    e.step(&mut ());
    off.gfx.draw(&mut e, 1.0, f, &view);
    let before = scans(&off);
    for k in 0..120 {
        e.step(&mut ());
        off.gfx.draw(&mut e, 1.0, f + 1 + k, &view);
    }
    let n = scans(&off) - before;
    eprintln!("tiles of grass scanned in 2 s of flowing water: {n}");
    assert!((1..=240).contains(&n), "{n} scans");
}

/// A post burning in a meadow: the blades and the flames are drawn one after
/// the other, each with what it reads (the flames took what the pass before
/// them had bound, and the first frame with both in view failed).
#[test]
fn a_fire_in_a_meadow_is_drawn_among_the_blades() {
    let mut world = World::with_chunks(dm(4, 4, 4));
    world.fill_box(IVec3::ZERO, dm(16, 4, 16), ids::GRASS);
    world.fill_box(dm(7, 4, 7), dm(9, 7, 9), ids::PLANKS);
    let mut e = Engine::new(world).unwrap();
    let eye = Vec3::new(8.0, 7.0, 0.5) * S;
    e.camera = Camera::look_at(eye, Vec3::new(8.0, 6.0, 8.0) * S, 70.0);
    let _turn = gpu_turn();
    let mut off = match papinvox_app::Offscreen::new(&mut e, (96, 64), &Default::default()) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("{err}"),
    };
    let view = off.texture().create_view(&Default::default());
    let play = |e: &mut Engine, off: &mut papinvox_app::Offscreen, frames: std::ops::Range<u32>| {
        for f in frames {
            e.step(&mut ());
            off.gfx.draw(e, 1.0, f, &view);
        }
        off.read_rgba()
    };
    let glow = |picture: &[u8]| picture.chunks(4).filter(|p| p[0] > 200 && p[0] as i32 - p[2] as i32 > 90).count();
    let before = glow(&play(&mut e, &mut off, 0..20));
    assert!(off.gfx.renderer.grass.scanned > 0, "blades stand around the post");
    e.ignite(dm(8, 6, 7));
    let after = glow(&play(&mut e, &mut off, 20..140));
    assert!(after > before + 40, "the flames show: {before} glowing pixels before, {after} after");
}

/// A drop of rain is in each place for one frame. Averaged over the frames
/// as the land behind it is, it was as good as gone from the picture.
#[test]
fn drops_that_fall_past_are_seen() {
    let mut e = Engine::new(World::with_chunks(dm(4, 4, 4))).unwrap();
    let eye = Vec3::new(8.0, 8.0, 0.5) * S;
    e.camera = Camera::look_at(eye, eye + Vec3::Z, 70.0);
    let _turn = gpu_turn();
    let size = (320, 180);
    let mut off = match papinvox_app::Offscreen::new(&mut e, size, &papinvox_app::Config { render_scale: 1.0, ..Default::default() }) {
        Ok(off) => off,
        Err(err) if err == "no GPU adapter" => return,
        Err(err) => panic!("{err}"),
    };
    let seen = [false, true].map(|taa| {
        e.settings = papinvox_render::FrameSettings { rain: 1.0, clouds: 0.0, shafts: false, bloom: false, grass: false, taa, ..Default::default() };
        let mut specks = 0;
        for f in 0..60 {
            off.draw_frame(&mut e, &mut (), 0.0, 1.0 / 60.0);
            if f < 40 {
                continue;
            }
            // what stands out from what is to the left and to the right of it
            let (w, pixels) = (size.0 as usize, off.read_rgba());
            let light = |i: usize| pixels[4 * i..4 * i + 3].iter().map(|&v| i32::from(v)).sum::<i32>();
            let stands_out = |i: &usize| (light(*i) - light(i - 3)).abs().min((light(*i) - light(i + 3)).abs()) > 45;
            specks += (0..size.1 as usize).flat_map(|y| (3..w - 3).map(move |x| y * w + x)).filter(stands_out).count();
        }
        specks / 20
    });
    eprintln!("specks of rain in a frame: {seen:?} without and with the frames averaged");
    assert!(seen[0] > 50 && seen[1] * 2 > seen[0], "{seen:?}");
}

/// A picture by the light of `sun` once it has arrived: it goes over to
/// where it is in a few frames.
fn capture_sun(off: &mut papinvox_app::Offscreen, camera: &Camera, sun: Vec3, shadows: bool) -> Vec<u8> {
    (0..SUN_FRAMES).for_each(|_| _ = capture_view(off, camera, sun, false, shadows));
    capture_view(off, camera, sun, false, shadows)
}
const SUN_FRAMES: u32 = 14;

/// Walls of stone with a wall face whose cells stand out and back a little,
/// as stones and boards have them.
fn rough(world: &mut World, lo: IVec3, hi: IVec3, axis: usize) {
    for a in (lo.y..hi.y).step_by(5) {
        let across = if axis == 0 { 2 } else { 0 };
        for b in (lo[across]..hi[across]).step_by(7) {
            if (a / 5 * 31 + b / 7 * 17) % 3 == 0 {
                let (mut from, mut to) = (lo.with_y(a), hi.with_y((a + 4).min(hi.y)));
                (from[across], to[across]) = (b, (b + 6).min(hi[across]));
                world.fill_box(from, to, ids::STONE);
            }
        }
    }
}

/// The sun does not get into a room without a window, whichever way it
/// shines and however flat along a wall: a room with walls a hand thick is
/// as dark inside as one in solid rock.
#[test]
fn no_sun_gets_into_a_closed_room() {
    let (lo, hi) = (dm(20, 10, 20), dm(70, 35, 75));
    let build = |thick: i32| {
        let mut w = World::with_chunks(dm(3, 2, 3));
        w.fill_box(IVec3::ZERO, dm(96, 10, 96), ids::STONE);
        w.fill_box(lo - IVec3::new(thick, 4, thick), hi + thick, ids::STONE);
        w.fill_box(lo, hi, AIR);
        for (axis, at) in [(0, lo.x), (0, hi.x - 1), (2, lo.z), (2, hi.z - 1)] {
            let (mut a, mut b) = (lo, hi);
            (a[axis], b[axis]) = (at, at + 1);
            rough(&mut w, a, b, axis);
        }
        w
    };
    let _turn = gpu_turn();
    let size = (240, 160);
    let corner = |x: f32, z: f32| (dmf(45., 24., 47.), dmf(x, 21., z));
    let views = [corner(20., 20.), corner(70., 20.), corner(20., 75.), corner(70., 75.)];
    let suns: Vec<Vec3> = (0..12).map(|i| (i as f32 * 30. + 4.).to_radians()).map(|a| Vec3::new(a.cos(), if a > 3. { 0.35 } else { 0.8 }, a.sin())).collect();
    let mut shots = vec![];
    for thick in [dm(20, 0, 0).x, dm(2, 0, 0).x + dm(1, 0, 0).x / 2] {
        let Some(mut off) = render_test_world(build(thick), size) else { return };
        let mut all = vec![];
        for (eye, at) in views {
            let camera = Camera::look_at(eye, at, 80.);
            all.extend(suns.iter().map(|&s| capture_sun(&mut off, &camera, s, true)));
        }
        shots.push(all);
    }
    let bright = |a: &[u8], b: &[u8]| a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| (0..3).any(|i| b[i] > a[i].saturating_add(6))).count();
    let leaks: Vec<usize> = shots[0].iter().zip(&shots[1]).map(|(a, b)| bright(a, b)).collect();
    assert!(leaks.iter().all(|&n| n == 0), "pixels the sun gets to, by view and by where it stands: {leaks:?}");
}

/// What is in the sun is lit and what is not is not, on rough walls that it
/// shines along as on others: compared with a ray to the sun for each pixel.
#[test]
fn the_light_falls_where_the_sun_reaches() {
    let mut w = World::with_chunks(dm(4, 3, 4));
    w.fill_box(IVec3::ZERO, dm(128, 10, 128), ids::STONE);
    let (lo, hi) = (dm(40, 10, 40), dm(90, 40, 80));
    w.fill_box(lo, hi, ids::STONE);
    for (axis, at) in [(0, lo.x - 1), (0, hi.x), (2, lo.z - 1), (2, hi.z)] {
        let (mut a, mut b) = (lo, hi);
        (a[axis], b[axis]) = (at, at + 1);
        rough(&mut w, a, b, axis);
    }
    // posts and a lintel before it, and eaves
    for x in [45, 60, 75] {
        w.fill_box(dm(x, 10, 34), dm(x + 2, 30, 36), ids::STONE);
    }
    w.fill_box(dm(44, 30, 34), dm(78, 32, 40), ids::STONE);
    w.fill_box(lo.with_y(hi.y) - dm(3, 0, 3), hi + dm(3, 1, 3), ids::STONE);
    let engine = Engine::new(w.snapshot()).unwrap();
    let _turn = gpu_turn();
    let size = (240, 160);
    let Some(mut off) = render_test_world(w, size) else { return };
    let (eye, at) = (dmf(20., 28., 12.), dmf(58., 20., 45.));
    let camera = Camera::look_at(eye, at, 65.);
    let (forward, right, up) = camera.basis();
    let half = 32.5f32.to_radians().tan();
    let grid = engine.grid();
    // by how squarely the sun shines on the face: lit but dark, dark but
    // lit, and how many there are
    let mut bins = [[0usize; 3]; 4];
    for i in 0..24 {
        let a = (i as f32 * 15. + 4.).to_radians();
        let sun = Vec3::new(a.cos(), [0.35, 0.7, 1.4][i % 3], a.sin()).normalize();
        // (how much of the sun gets there, whatever colour it has)
        let mut look = |shadows| {
            (0..SUN_FRAMES).for_each(|_| _ = capture_view(&mut off, &camera, sun, false, shadows));
            capture(&mut off, &camera, papinvox_render::FrameSettings { debug_mode: 5, shadows, ..plain(sun) })
        };
        let (shown, full) = (look(true), look(false));
        for y in 0..size.1 {
            for x in 0..size.0 {
                let u = (2. * (x as f32 + 0.5) / size.0 as f32 - 1.) * half * size.0 as f32 / size.1 as f32;
                let v = (1. - 2. * (y as f32 + 0.5) / size.1 as f32) * half;
                let d = (forward + right * u + up * v).normalize();
                let Some(r) = grid.raycast(eye, d, 4096).hit() else { continue };
                let n = r.normal.as_vec3();
                let ns = n.dot(sun);
                if ns < 0.03 {
                    continue;
                }
                let open = grid.raycast(eye + d * r.t + n * 0.02, sun, 4096).hit().is_none();
                let i = ((y * size.0 + x) * 4) as usize;
                // (none where the wall, without its dents, faces away: the
                // light goes by that, and no shadow is missing)
                let sunny = full[i + 1] > 0;
                let share = f32::from(shown[i + 1]) / f32::from(full[i + 1].max(1));
                let bin = &mut bins[if ns < 0.1 {
                    0
                } else if ns < 0.25 {
                    1
                } else if ns < 0.6 {
                    2
                } else {
                    3
                }];
                bin[0] += usize::from(sunny && open && share < 0.93);
                bin[1] += usize::from(sunny && !open && share > 0.97);
                bin[2] += 1;
            }
        }
    }
    let [dark, lit] = [0, 1].map(|k| bins.map(|b| b[k] as f32 / b[2].max(1) as f32));
    assert!(bins.iter().all(|b| b[2] > 5000), "too few pixels: {bins:?}");
    // (a texel of its map is wider than the dents of a wall, which it shines
    // over where it shines along it)
    assert!(dark.iter().zip([0.04, 0.04, 0.02, 0.02]).all(|(w, most)| *w < most), "dark though in the sun: {dark:?}");
    assert!(lit.iter().zip([0.25, 0.12, 0.02, 0.02]).all(|(w, most)| *w < most), "lit though in the shade: {lit:?}");
}
