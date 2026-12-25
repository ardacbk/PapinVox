//! Pictures (`--shot DIR`, `--materials DIR`): what the land looks like
//! near, far and at the horizon, and every material on its own.

use glam::{IVec3, Vec3};
use papinvox_app::args::{refuse, Args};
use papinvox_app::{Config, DayNight, Engine, Offscreen};
use papinvox_core::far::FarLand;
use papinvox_core::world::World;
use papinvox_core::RES;
use papinvox_render::Camera;

use crate::Demo;

/// A view: metres east and south of the start, metres over the ground, and
/// where the camera looks (yaw and pitch in degrees, yaw 0 to the north, 90
/// to the east).
type View = [f32; 5];

/// The views of a landscape.
const VIEWS: [(&str, View); 8] = [
    ("start", [0.0, 0.0, 1.7, 40.0, -4.0]),
    ("rise-n", [0.0, 0.0, 30.0, 0.0, -8.0]),
    ("rise-e", [0.0, 0.0, 30.0, 90.0, -8.0]),
    ("rise-s", [0.0, 0.0, 30.0, 180.0, -8.0]),
    ("rise-w", [0.0, 0.0, 30.0, 270.0, -8.0]),
    ("high-ne", [0.0, 0.0, 120.0, 45.0, -14.0]),
    ("high-sw", [0.0, 0.0, 120.0, 225.0, -14.0]),
    ("walk", [180.0, -140.0, 1.7, 60.0, 2.0]),
];

/// `name:east,south,up,yaw,pitch`, joined by spaces or semicolons.
fn parse(list: &str) -> Option<Vec<(String, View)>> {
    list.split([' ', ';'])
        .filter(|v| !v.is_empty())
        .map(|v| {
            let (name, at) = v.split_once(':')?;
            let at: Vec<f32> = at.split(',').map(str::parse).collect::<Result<_, _>>().ok()?;
            Some((name.to_owned(), at.try_into().ok()?))
        })
        .collect()
}

/// `--shot DIR`: the scene's first view, and [`VIEWS`] or those of `--views`
/// in a landscape, at `--hour H` of the day. With `--run S` the world goes
/// on for S seconds at each before the picture is taken.
pub(crate) fn views(mut e: Engine, dir: &str, args: &Args, config: &Config) {
    std::fs::create_dir_all(dir).expect("picture directory");
    if let Some(hour) = args.parse("--hour", "an hour of the day").unwrap_or_else(|e| refuse(e)) {
        e.day = Some(DayNight::at(hour));
    }
    let run = args.parse("--run", "seconds").unwrap_or_else(|e| refuse(e)).unwrap_or(0.0f32);
    e.resume_menu();
    e.controls.editing = false;
    let land = FarLand::new(&e.origin).is_some();
    let views = match args.value("--views") {
        Some(list) => parse(list).unwrap_or_else(|| refuse("--views needs \"name:east,south,up,yaw,pitch ...\"")),
        None if land => VIEWS.iter().map(|&(name, at)| (name.to_owned(), at)).collect(),
        None => vec![],
    };
    e.wait_lod();
    let mut gpu = Offscreen::new(&mut e, (1920, 1080), config).expect("graphics");
    let start = e.camera.clone();
    let p = start.pos * papinvox_core::VOXEL_M;
    println!("the start is at ({:.1}, {:.1}, {:.1}) m", p.x, p.y, p.z);
    let mut shot = |e: &mut Engine, name: &str| {
        for _ in 0..90.max((run * 60.0) as usize) {
            if run > 0.0 {
                e.step(&mut Demo::default());
            }
            gpu.draw_frame(e, &mut Demo::default(), 1.0, 1.0 / 60.0);
        }
        let file = format!("{dir}/{name}.bmp");
        gpu.save(&file).expect("write picture");
        let t = gpu.gfx.renderer.pass_times(&gpu.gfx.device).unwrap_or_default();
        let part = |v: Option<f64>| v.unwrap_or(0.0);
        let (ms, primary, shading) = (t.total(), part(t.primary), part(t.shading));
        println!(
            "{file}: {ms:.1} ms on the graphics card (primary {primary:.1}, shading {shading:.1}, after {:.1}), the eye {:.2} m up",
            part(t.after),
            e.camera.pos.y * papinvox_core::VOXEL_M
        );
    };
    shot(&mut e, "first");
    let m = Engine::cells_per_metre();
    for (name, [east, south, up, yaw, pitch]) in views {
        let at = start.pos + Vec3::new(east, 0.0, south) * m;
        e.walk_at(at.x, at.z);
        let ground = e.player.as_ref().map_or(at.y, |p| p.pos.y);
        e.fly();
        e.camera.pos = Vec3::new(at.x, ground + up * m, at.z);
        e.camera.yaw = (yaw - 90.0).to_radians();
        e.camera.pitch = pitch.to_radians();
        e.camera.fov_y = 70f32.to_radians();
        e.wait_lod();
        shot(&mut e, &name);
    }
}

/// `--steady DIR`: how evenly the picture changes while the camera stands
/// still and only the day goes on (24 minutes of it from `--hour`, for
/// `--run` seconds), at each of the views of `--shot`. For every frame: how
/// many of its pixels are plainly not what they were in the one before. A
/// shadow that creeps gives a low, even row of numbers; one that jumps gives
/// peaks, and the worst of them is kept as a picture.
pub(crate) fn steady(mut e: Engine, dir: &str, args: &Args, config: &Config) {
    const DAY_S: f32 = 24.0 * 60.0;
    const FPS: f32 = 60.0;
    std::fs::create_dir_all(dir).expect("picture directory");
    let hour = args.parse("--hour", "an hour of the day").unwrap_or_else(|e| refuse(e)).unwrap_or(papinvox_render::DEFAULT_HOUR);
    let frames = (args.parse("--run", "seconds").unwrap_or_else(|e| refuse(e)).unwrap_or(4.0f32) * FPS) as usize;
    e.resume_menu();
    e.controls.editing = false;
    // nothing moves but the sun
    e.settings.sway = 0.0;
    e.settings.wind = glam::Vec2::ZERO;
    e.wait_lod();
    let size = (1280, 720);
    let mut gpu = Offscreen::new(&mut e, size, config).expect("graphics");
    let start = e.camera.clone();
    let m = Engine::cells_per_metre();
    let views = match args.value("--views") {
        Some(list) => parse(list).unwrap_or_else(|| refuse("--views needs \"name:east,south,up,yaw,pitch ...\"")),
        None => VIEWS.iter().map(|&(name, at)| (name.to_owned(), at)).collect(),
    };
    for (name, [east, south, up, yaw, pitch]) in views {
        let at = start.pos + Vec3::new(east, 0.0, south) * m;
        e.walk_at(at.x, at.z);
        let ground = e.player.as_ref().map_or(at.y, |p| p.pos.y);
        e.fly();
        e.camera.pos = Vec3::new(at.x, ground + up * m, at.z);
        e.camera.yaw = (yaw - 90.0).to_radians();
        e.camera.pitch = pitch.to_radians();
        e.camera.fov_y = 70f32.to_radians();
        e.day = Some(DayNight::at(hour).lasting(DAY_S));
        e.wait_lod();
        for _ in 0..120 {
            gpu.draw_frame(&mut e, &mut Demo::default(), 1.0, 1.0 / FPS);
        }
        let luma = |p: &[u8]| (2 * i32::from(p[0]) + 5 * i32::from(p[1]) + i32::from(p[2])) / 8;
        let mut last = gpu.read_rgba();
        let mut changed = Vec::with_capacity(frames);
        let mut worst = (0, vec![]);
        for _ in 0..frames {
            gpu.draw_frame(&mut e, &mut Demo::default(), 1.0, 1.0 / FPS);
            let now = gpu.read_rgba();
            let apart = |(a, b): (&[u8], &[u8])| (luma(a) - luma(b)).abs();
            let n = now.chunks_exact(4).zip(last.chunks_exact(4)).filter(|&p| apart(p) >= 6).count();
            if n > worst.0 {
                let marks = now.chunks_exact(4).zip(last.chunks_exact(4)).flat_map(|p| [(apart(p) * 12).min(255) as u8, p.0[1] / 3, p.0[2] / 3, 255]);
                worst = (n, marks.collect());
            }
            changed.push(1000.0 * n as f32 / (size.0 * size.1) as f32);
            last = now;
        }
        let row: Vec<String> = changed.iter().map(|c| format!("{c:.1}")).collect();
        changed.sort_by(f32::total_cmp);
        let at = |q: usize| changed[(changed.len() - 1) * q / 100];
        println!("{name}: pixels changed a frame, in 1000: p50 {:.2} p90 {:.2} p99 {:.2} most {:.2}\n  {}", at(50), at(90), at(99), at(100), row.join(" "));
        gpu.save(format!("{dir}/{name}.bmp")).expect("write picture");
        papinvox_app::save_bmp(format!("{dir}/{name}-worst.bmp"), size, &worst.1).expect("write picture");
    }
}

/// Smooth random heights, -1 to 1, one lump per unit. Never repeats.
fn bumps(x: f32, y: f32, seed: u32) -> f32 {
    let (a, b) = (x.floor(), y.floor());
    let ease = |t: f32| t * t * (3. - 2. * t);
    let (s, t) = (ease(x - a), ease(y - b));
    let at = |i: i32, j: i32| papinvox_core::rng::hash2(seed, a as i32 + i, b as i32 + j) as f32 / u32::MAX as f32 * 2. - 1.;
    let row = |j| at(0, j) * (1. - s) + at(1, j) * s;
    row(0) * (1. - t) + row(1) * t
}

/// `--materials DIR`: every solid material as a rough block in daylight,
/// four to a picture (`--looks FILE` tries another recipe file).
pub(crate) fn materials(dir: &str, config: &Config) {
    std::fs::create_dir_all(dir).expect("picture directory");
    let m = (10 * RES) as f32;
    let all: Vec<_> = papinvox_core::material::catalog().iter().filter(|m| !m.transparent).map(|m| (m.id, m.key)).collect();
    for (page, group) in all.chunks(4).enumerate() {
        let mut world = World::with_chunks(IVec3::new(4, 2, 2) * RES);
        for x in 0..128 * RES {
            let mat = group[((x / (32 * RES)) as usize).min(group.len() - 1)].0;
            let u = x as f32 / m;
            for y in 0..36 * RES {
                let v = y as f32 / m;
                // steep below, a broken slope above, like a natural bank
                let z = 2.6 + 0.3 * bumps(u * 0.8, v * 0.8, 4) + 0.12 * bumps(u * 2.9, v * 2.9, 5) + (v - 2.2).max(0.0) * 1.3;
                world.fill_box(IVec3::new(x, y, (z * m) as i32), IVec3::new(x + 1, y + 1, 64 * RES), mat);
            }
        }
        let mut e = Engine::new(world).expect("world");
        e.resume_menu();
        e.controls.editing = false;
        e.settings.sun_dir = Vec3::new(-0.55, 0.8, -0.6).normalize();
        e.camera = Camera::look_at(Vec3::new(6.4, 2.4, -2.5) * m, Vec3::new(6.4, 1.75, 3.0) * m, 42.0);
        let mut gpu = Offscreen::new(&mut e, (1920, 720), config).expect("graphics");
        for _ in 0..16 {
            gpu.draw_frame(&mut e, &mut (), 0.0, 1.0 / 60.0);
        }
        gpu.save(format!("{dir}/{page:02}.bmp")).expect("write picture");
        println!("{page:02}: {}", group.iter().map(|g| g.1).collect::<Vec<_>>().join(", "));
    }
}
