//! Stills of the open country (`--vista <dir>`): what the land looks like
//! near, far and at the horizon.

use super::*;

/// Where the pictures are taken from: name, metres east and south of the
/// start, metres over the ground, and where the camera looks (yaw and pitch
/// in degrees, yaw 0 to the north, 90 to the east).
const VIEWS: [(&str, [f32; 5]); 8] = [
    ("start", [0.0, 0.0, 1.7, 40.0, -4.0]),
    ("rise-n", [0.0, 0.0, 30.0, 0.0, -8.0]),
    ("rise-e", [0.0, 0.0, 30.0, 90.0, -8.0]),
    ("rise-s", [0.0, 0.0, 30.0, 180.0, -8.0]),
    ("rise-w", [0.0, 0.0, 30.0, 270.0, -8.0]),
    ("high-ne", [0.0, 0.0, 120.0, 45.0, -14.0]),
    ("high-sw", [0.0, 0.0, 120.0, 225.0, -14.0]),
    ("walk", [180.0, -140.0, 1.7, 60.0, 2.0]),
];

/// Take [`VIEWS`], or those given as `name:east,south,up,yaw,pitch` joined
/// by spaces.
pub(crate) fn vista(landscape: GenParams, dir: &str, views: Option<&str>) {
    let mut app = App::with_params_cached(landscape);
    let m = Engine::cells_per_metre();
    let _ = std::fs::create_dir_all(dir);
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (1920, 1080), &Config { auto_scale: false, ..Config::default() }).expect("device");
    let view = off.texture().create_view(&Default::default());
    let start = app.e.camera.clone();
    let views: Vec<(String, [f32; 5])> = match views {
        Some(list) => list
            .split_whitespace()
            .map(|v| {
                let (name, at) = v.split_once(':').expect("name:east,south,up,yaw,pitch");
                let at: Vec<f32> = at.split(',').map(|n| n.parse().expect("a number")).collect();
                (name.to_owned(), at.try_into().expect("five numbers"))
            })
            .collect(),
        None => VIEWS.iter().map(|&(name, at)| (name.to_owned(), at)).collect(),
    };
    let mut frame = 0;
    for (name, [east, south, up, yaw, pitch]) in views {
        app.e.walk_at(start.pos.x + east * m, start.pos.z + south * m);
        let eye = app.e.camera.pos + Vec3::Y * (up - 1.7) * m;
        app.e.fly();
        app.e.wait_lod();
        app.e.camera = start.clone();
        app.e.camera.pos = eye;
        app.e.camera.yaw = (yaw - 90.0).to_radians();
        app.e.camera.pitch = pitch.to_radians();
        app.e.camera.fov_y = 70f32.to_radians();
        let mut ms = vec![];
        for _ in 0..90 {
            let t = Instant::now();
            off.gfx.draw(&mut app.e, 1.0, 1.0 / 60.0, frame, &view);
            off.gfx.device.poll(wgpu::Maintain::Wait);
            ms.push(t.elapsed().as_secs_f32() * 1000.0);
            frame += 1;
        }
        ms.sort_by(f32::total_cmp);
        let file = format!("{dir}/{name}.bmp");
        println!("{file}: ground {:.0} m, median {:.1} ms", (eye.y / m) - up, ms[ms.len() / 2]);
        if let Err(e) = crate::offline::write_bmp(&file, 1920, 1080, &off.read_rgba()) {
            eprintln!("{file}: {e}");
        }
    }
}
