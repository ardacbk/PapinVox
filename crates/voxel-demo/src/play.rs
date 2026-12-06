//! `--play`: a scripted play session in the landscape, through the same frame
//! loop as the window (simulation ticks on the real clock, edits, uploads,
//! effects, grass, the trace), rendered offscreen at 1920 × 1080.
//!
//! The route goes from an open meadow into the densest woods, turns on the
//! spot, digs into the ground, cuts a tree, walks away and comes back. Each
//! frame records its wall time (CPU and GPU, waited for), the GPU pass times,
//! the slowest simulation tick in it and the bytes uploaded; each edit records
//! the time from the input to the end of the first frame that shows it.
//! `--record DIR` also writes every third frame (for a clip; the readback
//! slows it down, so measure without it).

use super::*;
use voxel_core::material::ids;

/// Trunks around a point at chest height (a 10 × 10 m square, 0.8 m steps).
pub(crate) fn woods_score(app: &App, x: f32, z: f32) -> i32 {
    let m = 10.0 * app.demo.params.res as f32;
    let ground = |x: f32, z: f32| voxel_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32;
    let mut n = 0;
    for dz in -6..=6 {
        for dx in -6..=6 {
            let q = Vec3::new(x + dx as f32 * 0.8 * m, 0.0, z + dz as f32 * 0.8 * m);
            let y = ground(q.x, q.z) + 1.2 * m;
            n += is_wood(app.e.sim.world.material(IVec3::new(q.x as i32, y as i32, q.z as i32))) as i32;
        }
    }
    n
}

pub(crate) fn is_wood(m: u16) -> bool {
    matches!(m, ids::LOG | ids::BARK_BIRCH | ids::BARK_PINE | ids::BARK_PLANE)
}

/// The densest woods: (score, point on the ground).
pub(crate) fn densest_woods(app: &App) -> (i32, Vec3) {
    let size = (app.demo.params.chunks * 32).as_vec3();
    let m = 10.0 * app.demo.params.res as f32;
    let mut best = (0, Vec3::ZERO);
    for k in 0..400 {
        let (x, z) = (size.x * (0.15 + 0.7 * (k % 20) as f32 / 19.0), size.z * (0.15 + 0.7 * (k / 20) as f32 / 19.0));
        let g = voxel_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32;
        if app.e.sim.world.material(Vec3::new(x, g + 1.6 * m, z).as_ivec3()) != AIR {
            continue;
        }
        let n = woods_score(app, x, z);
        if n > best.0 {
            best = (n, Vec3::new(x, g, z));
        }
    }
    best
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Open,
    IntoWoods,
    Turn,
    Dig,
    Cut,
    Away,
    Back,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Phase::Open => "open ground",
            Phase::IntoWoods => "into the woods",
            Phase::Turn => "quick turn",
            Phase::Dig => "dig",
            Phase::Cut => "tree cut",
            Phase::Away => "walk away",
            Phase::Back => "walk back",
        }
    }
}

struct FrameRec {
    phase: Phase,
    t: f32,
    ms: f64,
    cpu_ms: f64,
    gpu: voxel_render::PassTimes,
    ticks: u64,
    tick_ms: f64,
    upload: u64,
    bodies: usize,
}

/// An edit waiting to be seen: (label, cell, input time).
struct Pending {
    label: &'static str,
    cell: IVec3,
    at: Instant,
}

pub(crate) fn play(record: Option<&str>) {
    let mut app = App::new();
    let r = app.demo.params.res;
    let m = 10.0 * r as f32; // cells per metre
    let (w, h) = (1920u32, 1080u32);
    let config = voxel_app::Config { looks: app.demo.looks_path.clone(), ..voxel_app::Config::default() };
    let mut off = voxel_app::Offscreen::new(&mut app.e, (w, h), &config).expect("offscreen renderer");
    let info = off.gfx.adapter_info.clone();
    println!(
        "play: {} ({:?}, {} {}), {w}x{h}, voxel {} cm, source {}",
        info.name,
        info.backend,
        info.driver,
        info.driver_info,
        voxel_core::voxel_size_m() * 100.0,
        source_id()
    );
    app.e.input.captured = true;
    app.e.settings.shafts = std::env::var("VOX_SHAFTS").map_or(true, |v| v != "0");
    // VOX_BLOOM=0: without the bloom
    app.e.settings.bloom = std::env::var("VOX_BLOOM").map_or(true, |v| v != "0");

    // the route: the densest woods, a tree there, an open start 20–30 m away
    // whose straight way in stays out of the water
    let wl = app.demo.params.wl() as f32;
    let ground = |app: &App, x: f32, z: f32| voxel_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32;
    let (score, woods) = densest_woods(&app);
    let mut tree = None;
    for dz in -(6.0 * m) as i32..=(6.0 * m) as i32 {
        for dx in -(6.0 * m) as i32..=(6.0 * m) as i32 {
            let (x, z) = (woods.x + dx as f32, woods.z + dz as f32);
            let q = IVec3::new(x as i32, (ground(&app, x, z) + 1.0 * m) as i32, z as i32);
            let d = ((dx * dx + dz * dz) as f32).sqrt();
            if d > 1.5 * m && is_wood(app.e.sim.world.material(q)) && tree.is_none_or(|(bd, _)| d < bd) {
                tree = Some((d, q.as_vec3()));
            }
        }
    }
    let tree = tree.map(|t| t.1).expect("a tree near the woods");
    let mut start = None;
    'outer: for ring in [26.0f32, 22.0, 30.0, 18.0] {
        for k in 0..48 {
            let a = k as f32 * std::f32::consts::TAU / 48.0;
            let (x, z) = (woods.x + a.cos() * ring * m, woods.z + a.sin() * ring * m);
            let size = (app.demo.params.chunks * 32).as_vec3();
            if x < 2.0 * m || z < 2.0 * m || x > size.x - 2.0 * m || z > size.z - 2.0 * m {
                continue;
            }
            let dry = (0..=24).all(|i| {
                let f = i as f32 / 24.0;
                ground(&app, x + (woods.x - x) * f, z + (woods.z - z) * f) > wl + 0.3 * m
            });
            if dry && woods_score(&app, x, z) == 0 {
                start = Some(Vec3::new(x, ground(&app, x, z), z));
                break 'outer;
            }
        }
    }
    let start = start.expect("an open start");
    println!(
        "route: start ({:.1}, {:.1}) m → woods ({:.1}, {:.1}) m (trunk score {score}), tree to cut ({:.1}, {:.1}) m",
        start.x / m,
        start.z / m,
        woods.x / m,
        woods.z / m,
        tree.x / m,
        tree.z / m
    );
    let mut pl = Player::new(start + Vec3::Y);
    while pl.collides_at(&app.e.sim.world, pl.pos) {
        pl.pos.y += 1.0;
    }
    app.e.player = Some(pl);
    app.e.camera = Camera::look_at(app.e.player.as_ref().unwrap().eye(), woods + Vec3::Y * 1.6 * m, 70.0);
    // warm up: the first frames build the grass and fill the history
    for _ in 0..30 {
        off.frame(&mut app.e, &mut app.demo);
        off.gfx.device.poll(wgpu::Maintain::Wait);
    }
    off.reset_clock();

    let mut recs: Vec<FrameRec> = vec![];
    let mut pending: Vec<Pending> = vec![];
    let mut latencies: Vec<(&'static str, f64)> = vec![];
    let mut phase = Phase::Open;
    let mut phase_t0 = app.e.sim.tick;
    let mut stuck_s = 0.0f32;
    let mut last_pos = (app.e.sim.tick, app.e.player.as_ref().unwrap().pos);
    let mut jump_until = 0u64;
    // sidestepping around what is in the way: until when, and which side
    let mut side_until = 0u64;
    let mut side_left = false;
    let mut next_dig = 0u64;
    let mut cut_at: Option<(Instant, usize)> = None;
    let mut cut_report = String::new();
    let mut turn_yaw = 0.0f32;
    let away_dir = (start - woods).with_y(0.0).normalize_or_zero();
    let mut away_from = Vec3::ZERO;
    let shots_dir = record.map(|d| {
        let _ = std::fs::create_dir_all(d);
        d.to_string()
    });
    let mut frame_no = 0u32;
    loop {
        let tick = app.e.sim.tick;
        let secs = (tick - phase_t0) as f32 / 60.0;
        let feet = app.e.player.as_ref().map_or(app.e.camera.pos, |p| p.pos);
        let eye = app.e.camera.pos;
        app.e.input.clear_keys();
        let mut next = None;
        let walk_to = |app: &mut App, to: Vec3| {
            let look = Camera::look_at(eye, to.with_y(eye.y), 70.0);
            app.e.camera.yaw = look.yaw;
            app.e.camera.pitch *= 0.9;
            app.e.input.set_key(KeyCode::KeyW, true);
        };
        match phase {
            Phase::Open => {
                walk_to(&mut app, woods);
                if secs >= 5.0 {
                    next = Some(Phase::IntoWoods);
                }
            }
            Phase::IntoWoods => {
                walk_to(&mut app, woods);
                if feet.with_y(0.0).distance(woods.with_y(0.0)) < 1.5 * m || secs >= 15.0 {
                    next = Some(Phase::Turn);
                }
            }
            Phase::Turn => {
                if secs == 0.0 {
                    turn_yaw = app.e.camera.yaw;
                }
                app.e.camera.yaw = turn_yaw + std::f32::consts::TAU * (secs / 0.8).min(1.0);
                if secs >= 1.2 {
                    next = Some(Phase::Dig);
                }
            }
            Phase::Dig => {
                // look at the ground two metres ahead, a click every 20 ticks
                app.e.camera.pitch = -0.6;
                if tick >= next_dig && secs < 3.0 {
                    if let Some(hit) = app.pick() {
                        app.e.use_tool(true);
                        pending.push(Pending { label: "dig", cell: hit.cell, at: Instant::now() });
                    }
                    next_dig = tick + 20;
                }
                if secs >= 3.5 {
                    next = Some(Phase::Cut);
                }
            }
            Phase::Cut => {
                let aim = tree + Vec3::splat(0.5);
                let look = Camera::look_at(eye, aim, 70.0);
                app.e.camera.yaw = look.yaw;
                app.e.camera.pitch = look.pitch;
                if cut_at.is_none() {
                    // a bigger brush for the trunk (]), then one click
                    let brush = std::mem::replace(&mut app.e.controls.brush, 6 * r);
                    let hit = app.pick();
                    let what = hit.map(|h| app.e.sim.world.material(h.cell));
                    app.e.use_tool(true);
                    app.e.controls.brush = brush;
                    if let Some(h) = hit {
                        pending.push(Pending { label: "tree cut", cell: h.cell, at: Instant::now() });
                    }
                    cut_report = format!(
                        "cut: aim {:?}, material {:?}, distance {:.1} m",
                        hit.map(|h| h.cell),
                        what.map(|m| catalog()[m as usize].key),
                        hit.map_or(0.0, |h| h.t / m)
                    );
                    cut_at = Some((Instant::now(), app.e.sim.bodies.len()));
                }
                if secs >= 4.0 {
                    // look up the cut trunk: is the crown gone?
                    let look = Camera::look_at(eye, aim + Vec3::Y * 2.5 * m, 70.0);
                    app.e.camera.yaw = look.yaw;
                    app.e.camera.pitch = look.pitch;
                }
                if secs >= 6.0 {
                    away_from = feet;
                    next = Some(Phase::Away);
                }
            }
            Phase::Away => {
                walk_to(&mut app, away_from + away_dir * 40.0 * m);
                if secs >= 7.0 {
                    next = Some(Phase::Back);
                }
            }
            Phase::Back => {
                if secs < 6.0 {
                    walk_to(&mut app, tree);
                } else {
                    let look = Camera::look_at(eye, tree, 70.0);
                    app.e.camera.yaw = look.yaw;
                    app.e.camera.pitch = look.pitch;
                }
                if secs >= 7.5 {
                    break;
                }
            }
        }
        // a stuck walker does what a player does: jumps and steps aside,
        // the other side next time (the time counts against the route)
        if app.e.input.down(KeyCode::KeyW) {
            if tick >= last_pos.0 + 30 {
                if feet.distance(last_pos.1) < 0.25 * m {
                    stuck_s += (tick - last_pos.0) as f32 / 60.0;
                    jump_until = tick + 12;
                    side_until = tick + 40;
                    side_left = !side_left;
                }
                last_pos = (tick, feet);
            }
            if tick < jump_until {
                app.e.input.set_key(KeyCode::Space, true);
            }
            if tick < side_until {
                app.e.input.set_key(if side_left { KeyCode::KeyA } else { KeyCode::KeyD }, true);
            }
        } else {
            last_pos = (tick, feet);
        }
        if let Some(n) = next {
            phase = n;
            phase_t0 = app.e.sim.tick;
        }

        // one frame of the live loop, waited for
        app.e.sim.counters.max_tick_us = 0;
        let ticks0 = app.e.sim.tick;
        let up0 = off.gfx.renderer.uploads.total_bytes;
        let t = Instant::now();
        off.frame(&mut app.e, &mut app.demo);
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        let g = &off.gfx;
        g.device.poll(wgpu::Maintain::Wait);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let done = Instant::now();
        let gpu = g.renderer.pass_times(&g.device).unwrap_or_default();
        recs.push(FrameRec {
            phase,
            t: (app.e.sim.tick - phase_t0) as f32 / 60.0,
            ms,
            cpu_ms,
            gpu,
            ticks: app.e.sim.tick - ticks0,
            tick_ms: app.e.sim.counters.max_tick_us as f64 / 1e3,
            upload: g.renderer.uploads.total_bytes - up0,
            bodies: app.e.sim.bodies.len(),
        });
        pending.retain(|p| {
            let seen = app.e.sim.world.material(p.cell) == AIR;
            if seen {
                latencies.push((p.label, (done - p.at).as_secs_f64() * 1e3));
            }
            !seen
        });
        if let Some((at, n0)) = cut_at {
            if app.e.sim.bodies.len() > n0 && !cut_report.contains("started to fall") {
                cut_report +=
                    &format!(" | the crown started to fall {:.0} ms after the cut ({} bodies)", at.elapsed().as_secs_f64() * 1e3, app.e.sim.bodies.len() - n0);
            }
        }
        if let (Some(dir), true) = (&shots_dir, frame_no.is_multiple_of(3)) {
            let _ = write_bmp(&format!("{dir}/{:05}.bmp", frame_no / 3), w, h, &off.read_rgba());
        }
        frame_no += 1;
        if recs.len() > 60 * 120 {
            println!("the route did not finish in 2 minutes, stopped");
            break;
        }
    }

    // summary per phase and for the whole route
    let summary = |name: &str, f: &[&FrameRec]| {
        if f.is_empty() {
            return;
        }
        let mut ms: Vec<f64> = f.iter().map(|r| r.ms).collect();
        ms.sort_by(f64::total_cmp);
        let pct = |p: f64| ms[((ms.len() as f64 - 1.0) * p).round() as usize];
        let avg = ms.iter().sum::<f64>() / ms.len() as f64;
        let n = f.len() as f64;
        let gt = f.iter().map(|r| r.gpu.trace).sum::<f64>() / n;
        let gall = f.iter().map(|r| r.gpu.total()).sum::<f64>() / n;
        let cpu = f.iter().map(|r| r.cpu_ms).sum::<f64>() / n;
        let tick = f.iter().map(|r| r.tick_ms).fold(0.0, f64::max);
        let up = f.iter().map(|r| r.upload).max().unwrap_or(0);
        let over = f.iter().filter(|r| r.ms > 1000.0 / 60.0).count();
        println!(
            "  {name:>15}: {:>4} frames | avg {avg:5.2} ms | p95 {:5.2} | p99 {:5.2} | longest {:6.2} | GPU trace {gt:5.2} (all passes {gall:5.2}) | CPU {cpu:4.2} | longest tick {tick:5.2} ms | largest upload {:.1} KiB | over 16.7 ms {over}",
            f.len(),
            pct(0.95),
            pct(0.99),
            ms[ms.len() - 1],
            up as f64 / 1024.0
        );
    };
    println!("frame times (CPU + GPU, waiting for every frame; no v-sync):");
    for p in [Phase::Open, Phase::IntoWoods, Phase::Turn, Phase::Dig, Phase::Cut, Phase::Away, Phase::Back] {
        let f: Vec<&FrameRec> = recs.iter().filter(|r| r.phase == p).collect();
        summary(p.name(), &f);
    }
    summary("whole route", &recs.iter().collect::<Vec<_>>());
    println!("stuck (walking without moving): {stuck_s:.1} s");
    for label in ["dig", "tree cut"] {
        let l: Vec<f64> = latencies.iter().filter(|(k, _)| *k == label).map(|(_, v)| *v).collect();
        if !l.is_empty() {
            println!(
                "latency, {label} → on screen: {} samples, avg {:.1} ms, longest {:.1} ms",
                l.len(),
                l.iter().sum::<f64>() / l.len() as f64,
                l.iter().copied().fold(0.0, f64::max)
            );
        }
    }
    if !pending.is_empty() {
        println!("edits never seen: {}", pending.len());
    }
    println!("{cut_report}");
    let c = &app.e.sim.counters;
    println!(
        "simulation: longest stages edit {:.2} ms, support {:.2} ms, water {:.2} ms, rigid bodies {:.2} ms; a support search waited at most {} ticks; searches out of budget {}",
        c.max_edit_us as f64 / 1e3,
        c.max_support_us as f64 / 1e3,
        c.max_water_us as f64 / 1e3,
        c.max_rigid_us as f64 / 1e3,
        c.max_support_wait_ticks,
        c.support_budget_hits
    );
    let _ = std::fs::create_dir_all("bench");
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let path = format!("bench/play_{stamp}.csv");
    let mut csv = format!(
        "# play source={} voxel_cm={}\nphase,t,ms,cpu_ms,gpu_trace_ms,gpu_total_ms,ticks,tick_ms,upload_bytes,bodies\n",
        source_id(),
        voxel_core::voxel_size_m() * 100.0
    );
    for r in &recs {
        csv += &format!(
            "{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.3},{},{}\n",
            r.phase.name(),
            r.t,
            r.ms,
            r.cpu_ms,
            r.gpu.trace,
            r.gpu.total(),
            r.ticks,
            r.tick_ms,
            r.upload,
            r.bodies
        );
    }
    match std::fs::write(&path, csv) {
        Ok(_) => println!("frame records: {path}"),
        Err(e) => eprintln!("cannot write the csv: {e}"),
    }
}
