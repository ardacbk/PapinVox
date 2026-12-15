//! Exercise the kit through normal mouse input, then compare a dry, snowy
//! and thawed view of the same cabin. No generator or stream work in timings.
use super::*;
use papinvox_app::{MouseButton, Offscreen, Tool};
use papinvox_core::{material::ids, world::World};

fn tap(e: &mut Engine, d: &mut Demo, b: MouseButton) {
    e.mouse(d, b, true);
    e.mouse(d, b, false);
    e.step(d);
}

fn wheel(e: &mut Engine, d: &mut Demo, n: i32) {
    for _ in 0..n {
        e.input.wheel = -1.;
        e.frame(d, 0.);
    }
}

/// Drive the same construction sequence in the isolated trial and on
/// real generated land. The origin is the centre of the cabin, at grade.
pub(super) fn assemble(e: &mut Engine, demo: &mut Demo, origin: IVec3, mut snap: impl FnMut(&mut Engine, &mut Demo, &str)) {
    let r = papinvox_core::res();
    let m = 10. * r as f32;
    let offset = origin - IVec3::new(80, 10, 80) * r;
    let view = |eye: Vec3, aim: Vec3, fov| Camera::look_at(offset.as_vec3() + eye * m, offset.as_vec3() + aim * m, fov);
    let aim = |e: &mut Engine, x, z| {
        let target = offset.as_vec3() + Vec3::new(x, 1., z) * m;
        e.camera = Camera::look_at(target + Vec3::new(0.01, 5. * m, 0.01), target, 60.);
    };
    let place = |e: &mut Engine, d: &mut Demo, x, z| {
        aim(e, x, z);
        let prev = e.history.len();
        let t = Instant::now();
        tap(e, d, MouseButton::Left);
        println!("part {} at ({x},{z}): {:.2} ms", prev + 1, t.elapsed().as_secs_f64() * 1000.);
        assert_eq!(e.history.len(), prev + 1, "placement at {x},{z}: {}", e.status);
    };
    e.camera = view(Vec3::new(10.6, 3.85, 2.05), Vec3::new(7., 1., 7.), 59.);
    snap(e, demo, "floor");
    let key = |e: &mut Engine, d: &mut Demo, code| {
        e.key(d, code, true);
        e.key(d, code, false);
    };
    key(e, demo, KeyCode::KeyZ);
    e.camera = view(Vec3::new(11.6, 4.9, 1.7), Vec3::new(9., 1., 9.), 59.);
    snap(e, demo, "span");
    tap(e, demo, MouseButton::Right);
    for (x, z) in [(7., 7.), (9., 7.), (7., 9.), (9., 9.)] {
        place(e, demo, x, z);
    }
    e.camera = view(Vec3::new(10.6, 3.85, 2.05), Vec3::new(7., 1.2, 7.), 59.);
    snap(e, demo, "blocked");
    key(e, demo, KeyCode::KeyV);
    key(e, demo, KeyCode::Digit3);
    e.camera = view(Vec3::new(8.75, 2.9, 2.05), Vec3::new(7., 1.19, 6.32), 62.);
    snap(e, demo, "arch");
    key(e, demo, KeyCode::KeyV);
    key(e, demo, KeyCode::Digit1);
    wheel(e, demo, 1);
    for x in [7., 9.] {
        place(e, demo, x, 9.7);
    }
    wheel(e, demo, 1);
    place(e, demo, 7., 6.3);
    wheel(e, demo, 1);
    e.camera = view(Vec3::new(11.4, 3.8, 1.3), Vec3::new(9., 1.18, 6.25), 60.);
    snap(e, demo, "window");
    // A standing player's eye, just outside the wall. Compare with the
    // placed piece from the same spot and exercise every facing material.
    let wall_view = view(Vec3::new(9.75, 2.55, 3.08), Vec3::new(9.18, 1.19, 6.34), 64.);
    e.camera = wall_view.clone();
    for name in ["preview", "brick", "sandstone"] {
        snap(e, demo, name);
        tap(e, demo, MouseButton::Middle);
    }
    let prev = e.history.len();
    tap(e, demo, MouseButton::Left);
    assert_eq!(e.history.len(), prev + 1, "place from ground: {}", e.status);
    e.controls.editing = false;
    e.camera = wall_view;
    snap(e, demo, "placed");
    e.controls.editing = true;
    tap(e, demo, MouseButton::Right);
    for x in [6.3, 9.7] {
        for z in [7., 9.] {
            place(e, demo, x, z);
        }
    }
    // Match both slopes at each end of the ridge.
    wheel(e, demo, 3);
    for x in [9.9, 6.1] {
        place(e, demo, x, 7.);
        e.input.set_key(KeyCode::ShiftLeft, true);
        tap(e, demo, MouseButton::Right);
        e.input.set_key(KeyCode::ShiftLeft, false);
        place(e, demo, x, 9.);
        for _ in 0..2 {
            tap(e, demo, MouseButton::Right);
        }
    }
    e.input.wheel = 1.;
    e.frame(demo, 0.);
    tap(e, demo, MouseButton::Right);
    for x in [7., 9.] {
        place(e, demo, x, 9.9);
    }
    for _ in 0..2 {
        tap(e, demo, MouseButton::Right);
    }
    for x in [7., 9.] {
        place(e, demo, x, 6.1);
    }
    // Every column of the floor must see a roof at the right height.
    for z in 60_i32..100 {
        let y = 36 + (z - 60).min(99 - z) / 2;
        for x in 60..100 {
            let cell = offset + IVec3::new(x, y, z) * r;
            assert_ne!(e.sim.world.material(cell), ids::AIR, "roof gap at {cell}");
        }
    }
}

pub(super) fn capture(dir: &str) {
    std::fs::create_dir_all(dir).expect("capture directory");
    let r = papinvox_core::res();
    let chunks = IVec3::new(5, 3, 5) * r;
    let mut w = World::with_chunks(chunks);
    w.fill_box(IVec3::ZERO, IVec3::new(160, 10, 160) * r, ids::GRASS);
    w.compact_all();
    let p = GenParams { scene: Scene::Stored, chunks, bridge: false, trees: false, ..GenParams::at_res(r) };
    let App { mut e, mut demo } = App::from_world(p, w, 0.);
    let m = 10. * r as f32;
    let size = (1280, 720);
    e.gpu_info.output_size = size;
    e.input.captured = true;
    e.equip_tool(Tool::Modules);
    e.camera = Camera::look_at(Vec3::new(4., 4., 2.) * m, Vec3::new(8., 1., 8.) * m, 60.);
    e.wait_lod();
    let mut gpu = Offscreen::new(&mut e, size, &Config { looks: super::field_shots::looks_arg(), ..Config::default() }).expect("graphics");
    println!("build trial, {}, {} cm", gpu.gfx.adapter_info.name, 100. * papinvox_core::voxel_size_m());
    let save = |gpu: &Offscreen, name: &str| write_bmp(&format!("{dir}/{name}.bmp"), size.0, size.1, &gpu.read_rgba()).unwrap();
    assemble(&mut e, &mut demo, IVec3::new(80, 10, 80) * r, |e, demo, name| {
        for _ in 0..18 {
            gpu.draw_frame(e, demo, 0., 1. / 60.);
        }
        save(&gpu, name);
    });
    // Retrofitting a window is a stamp followed by a single opening cut.
    // The existing shell stays in place and one undo restores both.
    e.camera = Camera::look_at(Vec3::new(8., 2.7, 13.35) * m, Vec3::new(9., 2.3, 10.) * m, 62.);
    wheel(&mut e, &mut demo, 9);
    e.input.set_key(KeyCode::ShiftLeft, true);
    let clock = Instant::now();
    for _ in 0..32 {
        gpu.draw_frame(&mut e, &mut demo, 0., 1. / 60.);
    }
    gpu.gfx.device.poll(wgpu::Maintain::Wait);
    println!("wall refit preview: {:.2} ms/frame", clock.elapsed().as_secs_f64() * 1000. / 32.);
    save(&gpu, "refit");
    let mark = e.history.len();
    let panel = IVec3::new(90, 24, 99) * r;
    let old = e.sim.world.material(panel);
    assert_eq!(old, ids::PLANKS);
    tap(&mut e, &mut demo, MouseButton::Left);
    e.input.set_key(KeyCode::ShiftLeft, false);
    assert_eq!(e.sim.world.material(panel), ids::AIR, "{}", e.status);
    assert_eq!(e.history.len(), mark + 1);
    assert!(e.undo_last());
    e.step(&mut demo);
    assert_eq!(e.sim.world.material(panel), old);
    e.status.clear();
    e.input.set_key(KeyCode::KeyX, true);
    for _ in 0..16 {
        gpu.draw_frame(&mut e, &mut demo, 0., 1. / 60.);
    }
    assert!(e.ui.blueprint.is_some());
    save(&gpu, "dismantle");
    tap(&mut e, &mut demo, MouseButton::Middle);
    tap(&mut e, &mut demo, MouseButton::Left);
    e.input.set_key(KeyCode::KeyX, false);
    assert_eq!(e.sim.world.material(panel), ids::AIR, "{}", e.status);
    assert!(e.undo_last());
    e.step(&mut demo);
    assert_eq!(e.sim.world.material(panel), old);
    e.status.clear();
    e.controls.editing = false;
    e.controls.carrying = false;
    e.settings.sun_dir = Vec3::new(0.51, 0.80, -0.72).normalize();
    for (name, eye, at) in [
        ("wood", Vec3::new(7.11, 2.62, 4.47), Vec3::new(8.12, 2.12, 6.15)),
        ("house", Vec3::new(11.9, 3.95, 1.52), Vec3::new(8., 2.68, 7.8)),
        ("grain", Vec3::new(8.07, 2.29, 4.64), Vec3::new(8.42, 2.13, 6.1)),
        ("distance", Vec3::new(13.3, 3.42, -2.6), Vec3::new(8., 2.8, 7.2)),
        ("ridge", Vec3::new(12.9, 5.5, 2.4), Vec3::new(8., 2.6, 7.8)),
    ] {
        e.camera = Camera::look_at(eye * m, at * m, 54.);
        for _ in 0..32 {
            gpu.draw_frame(&mut e, &mut demo, 0., 1. / 60.);
        }
        save(&gpu, name);
    }
    e.camera = Camera::look_at(Vec3::new(11.9, 4.95, 1.7) * m, Vec3::new(8., 2.6, 7.8) * m, 54.);
    for name in ["clear", "snowfall", "melt", "clear-again"] {
        if matches!(name, "snowfall" | "melt") {
            demo.key(&mut e, KeyCode::F12, true);
            for _ in 0..if name == "snowfall" { 900 } else { 210 } {
                e.step(&mut demo);
            }
        } else if name == "clear-again" {
            for _ in 0..600 {
                e.step(&mut demo);
            }
        }
        let mut times = vec![];
        for i in 0..180 {
            let start = Instant::now();
            gpu.draw_frame(&mut e, &mut demo, 0., 1. / 60.);
            gpu.gfx.device.poll(wgpu::Maintain::Wait);
            if i >= 80 {
                times.push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("{name} {:?}: p50 {:.2} p95 {:.2} ms", e.settings.snow, times[49], times[94]);
        save(&gpu, name);
    }
}
