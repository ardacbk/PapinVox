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
//! With `--live`, use the selected landscape and the window's simulation
//! budget and dynamic resolution. We still wait for each image to finish.

use super::*;
use papinvox_core::material::ids;

/// Trunks around a point at chest height (a 10 × 10 m square, 0.8 m steps).
pub(crate) fn woods_score(app: &App, x: f32, z: f32) -> i32 {
    let m = 10.0 * app.demo.params.res as f32;
    let ground = |x: f32, z: f32| papinvox_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32;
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
    matches!(m, ids::LOG | ids::BARK_BIRCH | ids::BARK_PINE | ids::BARK_PLANE | ids::HEARTWOOD)
}

/// The densest woods: (score, point on the ground).
pub(crate) fn densest_woods(app: &App) -> (i32, Vec3) {
    let size = (app.demo.params.chunks * 32).as_vec3();
    let m = 10.0 * app.demo.params.res as f32;
    let mut best = (0, Vec3::ZERO);
    for k in 0..400 {
        let (x, z) = (size.x * (0.15 + 0.7 * (k % 20) as f32 / 19.0), size.z * (0.15 + 0.7 * (k / 20) as f32 / 19.0));
        let g = papinvox_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32;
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
    gpu: papinvox_render::PassTimes,
    ticks: u64,
    tick_ms: f64,
    upload: u64,
    bodies: usize,
    scale: f32,
    dropped_s: f64,
}

/// An edit waiting to be seen: (label, cell, input time).
struct Pending {
    label: &'static str,
    cell: IVec3,
    at: Instant,
}

pub(crate) fn play(record: Option<&str>, landscape: Option<GenParams>, native: bool, fast_lighting: bool) {
    let live = landscape.is_some();
    let mut app = landscape.map_or_else(App::new, App::with_params);
    app.e.settings.fast_lighting = fast_lighting;
    let r = app.demo.params.res;
    let m = 10.0 * r as f32; // cells per metre
    let (w, h) = (1920u32, 1080u32);
    let config = papinvox_app::Config { auto_scale: !native, looks: app.demo.looks_path.clone(), ..papinvox_app::Config::default() };
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (w, h), &config).expect("offscreen renderer");
    let info = off.gfx.adapter_info.clone();
    println!(
        "play: {} ({:?}, {} {}), {w}x{h}, voxel {} cm, source {}",
        info.name,
        info.backend,
        info.driver,
        info.driver_info,
        papinvox_core::voxel_size_m() * 100.0,
        source_id()
    );
    app.e.input.captured = true;
    app.e.settings.shafts = std::env::var("VOX_SHAFTS").map_or(true, |v| v != "0");
    // VOX_BLOOM=0: without the bloom
    app.e.settings.bloom = std::env::var("VOX_BLOOM").map_or(true, |v| v != "0");

    // the route: the densest woods, a tree there, an open start 20–30 m away
    // whose straight way in stays out of the water
    let wl = app.demo.params.wl() as f32;
    let ground = |app: &App, x: f32, z: f32| papinvox_core::gen::column(&app.demo.params, x as i32, z as i32).0 as f32;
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
    if live {
        println!("window budgets, adaptive resolution {}, scene {:?}, seed {}", !native, app.demo.params.scene, app.demo.params.seed);
        app.e.wait_lod();
        off.reset_clock();
    }
    let frame = |off: &mut papinvox_app::Offscreen, app: &mut App| {
        if live {
            off.live_frame(&mut app.e, &mut app.demo)
        } else {
            off.frame(&mut app.e, &mut app.demo);
            0.
        }
    };
    // warm up: the first frames build the grass and fill the history
    for _ in 0..30 {
        frame(&mut off, &mut app);
        off.gfx.device.poll(wgpu::Maintain::Wait);
    }
    off.reset_clock();

    let mut recs: Vec<FrameRec> = vec![];
    let mut pending: Vec<Pending> = vec![];
    let mut fallen_tree = None;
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
        let dropped_s = frame(&mut off, &mut app);
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        let g = &mut off.gfx;
        g.device.poll(wgpu::Maintain::Wait);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let done = Instant::now();
        let gpu = if live { g.renderer.live_pass_times(&g.device) } else { g.renderer.pass_times(&g.device) }.unwrap_or_default();
        recs.push(FrameRec {
            scale: g.renderer.render_scale,
            dropped_s,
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
                fallen_tree = app.e.sim.bodies[n0..].iter().max_by_key(|b| b.solid).map(|b| b.id);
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
        // the trace's parts, where the device times inside its pass
        let part = |p: fn(&papinvox_render::PassTimes) -> Option<f64>| f.iter().map(|r| p(&r.gpu)).sum::<Option<f64>>().map(|t| t / n);
        let split = match (part(|g| g.before), part(|g| g.primary), part(|g| g.shading), part(|g| g.after)) {
            (Some(b), Some(p), Some(s), Some(a)) => format!(" [before {b:.2} primary {p:.2} shading {s:.2} after {a:.2}]"),
            _ => String::new(),
        };
        println!(
            "  {name:>15}: {:>4} frames | avg {avg:5.2} ms | p95 {:5.2} | p99 {:5.2} | longest {:6.2} | GPU trace {gt:5.2}{split} (all passes {gall:5.2}) | CPU {cpu:4.2} | longest tick {tick:5.2} ms | largest upload {:.1} KiB | over 16.7 ms {over}",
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
    if live && !recs.is_empty() {
        let mut scales: Vec<_> = recs.iter().map(|r| r.scale).collect();
        scales.sort_by(f32::total_cmp);
        let dropped = recs.iter().map(|r| r.dropped_s).sum::<f64>();
        let elapsed = recs.iter().map(|r| r.ticks).sum::<u64>() as f64 / 60. + dropped;
        println!(
            "render scale min/median/max: {:.0}/{:.0}/{:.0}%, simulation time dropped: {:.3} s of {:.2} s ({:.1}%)",
            scales[0] * 100.,
            scales[scales.len() / 2] * 100.,
            scales[scales.len() - 1] * 100.,
            dropped,
            elapsed,
            100. * dropped / elapsed.max(0.001)
        );
    }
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
    let stats = &app.e.sim.rigid.stats;
    println!(
        "physics peaks: mirror {:.2} ms, sync {:.2} ms, step {:.2} ms, water {:.2} ms",
        stats.max_mirror_us as f64 / 1e3,
        stats.max_sync_us as f64 / 1e3,
        stats.max_step_us as f64 / 1e3,
        stats.max_water_us as f64 / 1e3
    );
    let c = &app.e.sim.counters;
    println!(
        "simulation: longest stages edit {:.2} ms, support {:.2} ms, water {:.2} ms, rigid bodies {:.2} ms, streaming {:.2} ms; a support search waited at most {} ticks; searches out of budget {}",
        c.max_edit_us as f64 / 1e3,
        c.max_support_us as f64 / 1e3,
        c.max_water_us as f64 / 1e3,
        c.max_rigid_us as f64 / 1e3,
        c.max_stream_us as f64 / 1e3,
        c.max_support_wait_ticks,
        c.support_budget_hits
    );
    let _ = std::fs::create_dir_all("bench");
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let path = format!("bench/play_{stamp}.csv");
    let mut csv = format!(
        "# play source={} voxel_cm={} live={live} scene={:?} seed={}\nphase,t,ms,cpu_ms,gpu_trace_ms,gpu_total_ms,ticks,tick_ms,upload_bytes,bodies,scale,dropped_ms\n",
        source_id(),
        papinvox_core::voxel_size_m() * 100.0,
        app.demo.params.scene, app.demo.params.seed
    );
    for r in &recs {
        csv += &format!(
            "{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.3},{},{},{:.2},{:.3}\n",
            r.phase.name(),
            r.t,
            r.ms,
            r.cpu_ms,
            r.gpu.trace,
            r.gpu.total(),
            r.ticks,
            r.tick_ms,
            r.upload,
            r.bodies,
            r.scale,
            1000. * r.dropped_s
        );
    }
    match std::fs::write(&path, csv) {
        Ok(_) => println!("frame records: {path}"),
        Err(e) => eprintln!("cannot write the csv: {e}"),
    }
    if let Some(id) = fallen_tree {
        bench_fallen_tree(&mut app.e, id);
    }
}

/// After the rendered route, dig the trunk repeatedly through the simulation
/// edit path. Count only edits that actually removed body cells.
fn bench_fallen_tree(engine: &mut Engine, id: u64) {
    let mut edit_times = vec![];
    let mut tick_times = vec![];
    let mut cells = 0;
    let radius = (3 * papinvox_core::res()) as f32;
    for _ in 0..20 {
        let Some(body) = engine.sim.bodies.iter().find(|b| b.id == id) else { break };
        let Some(local) = body.solid_cells_yzx().find(|&c| is_wood(body.get(c))) else { break };
        let center = body.to_world(local.as_vec3() + Vec3::splat(0.5)).floor().as_ivec3();
        let op_id = engine.next_op();
        let sim = &mut engine.sim;
        sim.submit(Command::Edit { op_id, shape: EditShape::Sphere { center, radius }, material: AIR });
        sim.counters.max_edit_us = 0;
        sim.counters.max_tick_us = 0;
        let before = sim.counters.body_cells_dug;
        sim.step();
        if sim.counters.body_cells_dug > before {
            cells += sim.counters.body_cells_dug - before;
            edit_times.push(sim.counters.max_edit_us);
            tick_times.push(sim.counters.max_tick_us);
        }
    }
    if edit_times.is_empty() {
        println!("fallen-tree digs: no body cells hit");
        return;
    }
    edit_times.sort_unstable();
    tick_times.sort_unstable();
    let count = edit_times.len();
    let p95 = (95 * count).div_ceil(100) - 1;
    println!(
        "fallen-tree digs: {count} hits, {cells} body cells | CPU edit p95 {:.2} ms | whole simulation tick p95 {:.2} ms",
        edit_times[p95] as f64 / 1000.0,
        tick_times[p95] as f64 / 1000.0
    );
}

/// A repeatable large-tree cut and twenty grounded digs. Each measured
/// frame includes one fixed tick, the CPU mirror, uploads and the GPU wait.
pub(crate) fn play_tree(axe: bool) {
    let r = papinvox_core::res();
    let m = (10 * r) as f32;
    let mut app = App::with_params(GenParams::specimens(r, false));
    let base = papinvox_core::flora::specimens(&app.demo.params, false).1[15];
    let cut = base + Vec3::Y * (1.25 * m);
    app.e.camera = Camera::look_at(cut - Vec3::Z * (4.0 * m), cut, 70.0);
    app.e.input.captured = true;
    let config = Config { looks: app.demo.looks_path.clone(), ..Default::default() };
    let mut off = papinvox_app::Offscreen::new(&mut app.e, (1920, 1080), &config).expect("tree benchmark adapter");
    println!("tree benchmark: {}, 1920x1080, {} cm", off.gfx.adapter_info.name, 100.0 * papinvox_core::voxel_size_m());
    if axe {
        axe_trip(&mut app, &mut off, cut, m);
        return;
    }
    let mut draw_tick = |app: &mut App| {
        let uploaded = off.gfx.renderer.uploads.total_bytes;
        let begin = Instant::now();
        app.e.step(&mut app.demo);
        let step = begin.elapsed();
        off.draw_frame(&mut app.e, &mut app.demo, 1.0, DT as f32);
        off.gfx.device.poll(wgpu::Maintain::Wait);
        (begin.elapsed().as_secs_f64() * 1e3, step.as_secs_f64() * 1e3, off.gfx.renderer.uploads.total_bytes - uploaded)
    };
    for _ in 0..20 {
        draw_tick(&mut app);
    }
    let op_id = app.e.next_op();
    let c = cut.as_ivec3();
    let reach = IVec3::new(15 * r, r, 15 * r);
    app.e.sim.submit(Command::Edit { op_id, shape: EditShape::Box { min: c - reach, max: c + reach }, material: AIR });
    let begin = Instant::now();
    let mut ticks = 0;
    // the longest tick from the cut until the crown lies still
    let mut longest = 0.0f64;
    let id = loop {
        longest = longest.max(draw_tick(&mut app).1);
        ticks += 1;
        if let Some(body) = app.e.sim.bodies.iter().max_by_key(|b| b.solid) {
            println!(
                "detached {} cells in {ticks} ticks, {:.0} ms wall; longest support {:.1} ms",
                body.solid,
                begin.elapsed().as_secs_f64() * 1e3,
                app.e.sim.counters.max_support_us as f64 / 1e3
            );
            break body.id;
        }
        assert!(ticks < 1200, "plane tree never detached");
    };
    // Track displacement on a rendered frame separately from body creation.
    let b = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap();
    let marker = b.mass.com.with_y(b.dims.y as f32);
    let original = b.pattern.as_vec3() + marker;
    let mut first_motion = None;
    let mut poses = vec![];
    for after in 0..600 {
        let b = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap();
        poses.push((b.pos, b.rot));
        if first_motion.is_none() && b.to_world(marker).distance(original) >= 1.0 {
            first_motion = Some(after);
            println!("first cell of crown motion: {:.0} ms after the cut", begin.elapsed().as_secs_f64() * 1000.0);
        }
        if b.sleeping {
            break;
        }
        if first_motion.is_none() {
            longest = longest.max(draw_tick(&mut app).1);
        } else {
            let t = Instant::now();
            app.e.step(&mut app.demo);
            longest = longest.max(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let b = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap();
    let ground_tick = crown_at_ground(b, &poses, base.y + m * 0.1);
    println!("crown within 10 cm of the ground: {:?} ticks after detachment", ground_tick);
    println!("longest engine tick from the cut until the crown lay still: {longest:.1} ms");
    println!(
        "first cell of crown motion {:?} ticks after detachment; crown marker dropped {:.2} m, sleeping {}",
        first_motion,
        (original.y - b.to_world(marker).y) / m,
        b.sleeping
    );
    // Reference pose recorded after this plane tree fell onto the flat
    // specimen ground and went to sleep. Reuse the same grounded geometry
    // even on versions where the natural cut stops upright on the stump.
    let b = app.e.sim.bodies.iter_mut().find(|b| b.id == id).unwrap();
    b.pos = base + Vec3::new(-4.7963743, 0.66945153, 1.5920242) * m;
    b.rot = glam::Quat::from_xyzw(-0.895796, -0.26054153, 0.0011704031, 0.36009195).normalize();
    b.prev_pos = b.pos;
    b.prev_rot = b.rot;
    b.linvel = Vec3::ZERO;
    b.angvel = Vec3::ZERO;
    b.sleeping = true;
    app.e.sim.rigid = papinvox_core::physics::Physics::new();
    app.e.sim.rigid.sync(&app.e.sim.world, &[], &app.e.sim.bodies);
    let b = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap();
    let bottom = b.solid_cells().map(|(p, _)| b.to_world(p.as_vec3() + Vec3::splat(0.5)).y).fold(f32::INFINITY, f32::min);
    let clearance = (bottom - base.y) / m;
    let tilt = (b.rot * Vec3::Y).y.clamp(-1.0, 1.0).acos().to_degrees();
    println!("grounded setup: tilt {tilt:.1} degrees, lowest cell {clearance:.2} m above the ground, speed {:.3} m/s", b.linvel.length());
    assert!(clearance.abs() < 0.25 && tilt > 60.0 && b.sleeping, "fallen tree must be at rest on the ground before digging");
    let mut frames = vec![];
    let mut steps = vec![];
    let mut sims = vec![];
    let mut uploads = vec![];
    let mut playback = vec![];
    for _ in 0..20 {
        let Some(b) = app.e.sim.bodies.iter().find(|b| b.id == id) else { break };
        let Some(local) = b.solid_cells_yzx().find(|&c| is_wood(b.get(c))) else { break };
        let aim = b.to_world(local.as_vec3() + Vec3::splat(0.5));
        app.e.camera = Camera::look_at(aim + Vec3::new(0.0, 1.6, -2.0) * m, aim, 70.0);
        let op_id = app.e.next_op();
        app.e.sim.submit(Command::Edit { op_id, shape: EditShape::Sphere { center: aim.floor().as_ivec3(), radius: (3 * r) as f32 + 0.5 }, material: AIR });
        let before = app.e.sim.counters.body_cells_dug;
        app.e.sim.counters.max_tick_us = 0;
        let (frame, step, uploaded) = draw_tick(&mut app);
        assert!(app.e.sim.counters.body_cells_dug > before, "dig missed the tree");
        frames.push(frame);
        playback.push(frame);
        steps.push(step);
        sims.push(app.e.sim.counters.max_tick_us as f64 / 1e3);
        uploads.push(uploaded as f64);
        for _ in 1..8 {
            playback.push(draw_tick(&mut app).0);
        }
    }
    let p95 = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[(v.len() * 95).div_ceil(100) - 1]
    };
    assert_eq!(frames.len(), 20, "grounded hit count");
    println!("digging sequence: {} frames, p95 {:.2} ms", playback.len(), p95(playback));
    println!("{} grounded hits, p95: frame {:.2} ms, engine step {:.2} ms, simulation {:.2} ms", frames.len(), p95(frames), p95(steps), p95(sims));
    println!("grounded hit uploads, p95: {:.0} bytes", p95(uploads));
}

/// Check the saved trajectory after timing the cut. Along any x-row, the
/// lowest foliage cell under a rotation is always one of its two endpoints.
fn crown_at_ground(body: &papinvox_core::body::VoxelBody, poses: &[(Vec3, glam::Quat)], height: f32) -> Option<usize> {
    let mut rows = vec![];
    let cells: Vec<u16> = body.cells.iter().collect();
    for (i, row) in cells.chunks_exact(body.dims.x as usize).enumerate() {
        let leaf = |&m: &u16| papinvox_core::material::is_foliage(m);
        if let (Some(x0), Some(x1)) = (row.iter().position(leaf), row.iter().rposition(leaf)) {
            let start = Vec3::new(x0 as f32, (i as i32 % body.dims.y) as f32, (i as i32 / body.dims.y) as f32) + Vec3::splat(0.5);
            rows.push((start, (x1 - x0) as f32));
        }
    }
    poses.iter().position(|(pos, rot)| {
        let up = rot.inverse() * Vec3::Y;
        rows.iter().any(|(start, span)| pos.y + up.dot(*start) + up.x.min(0.0) * span <= height)
    })
}

/// Exercise the actual tool, hit test and frame scheduling. Frames keep
/// drawing while a snapshot is busy. Unlike the deterministic edit bench,
/// no step here blocks waiting for an unfinished support search.
fn axe_trip(app: &mut App, off: &mut papinvox_app::Offscreen, cut: Vec3, m: f32) {
    use papinvox_app::{MouseButton, Tool};
    let e = &mut app.e;
    e.camera = Camera::look_at(cut - Vec3::Z * 2.8 * m, cut, 68.);
    e.equip_tool(Tool::Axe);
    let frame = |e: &mut Engine, d: &mut Demo, off: &mut papinvox_app::Offscreen| {
        off.draw_frame(e, d, 1., DT as f32);
        off.gfx.device.poll(wgpu::Maintain::Wait);
    };
    for _ in 0..20 {
        e.step(&mut app.demo);
        frame(e, &mut app.demo, off);
    }
    println!("Axe contact: {:?}", e.pick(3.7).map(|h| (h.cell, h.material)));
    let mut samples = vec![];
    let mut peak = 0.;
    let mut pending = 0;
    let mut felled = false;
    let mut steps = 0;
    let start = Instant::now();
    e.mouse(&mut app.demo, MouseButton::Right, true);
    for n in 0..700 {
        let begin = Instant::now();
        if e.sim.step_ready() {
            e.step(&mut app.demo);
            steps += 1;
        } else {
            pending += 1;
        }
        let cpu = begin.elapsed().as_secs_f64() * 1000.;
        let uploaded = off.gfx.renderer.uploads.total_bytes;
        frame(e, &mut app.demo, off);
        let wall = begin.elapsed().as_secs_f64() * 1000.;
        samples.push(wall);
        if cpu > peak {
            peak = cpu;
            let c = &e.sim.counters;
            println!(
                "Frame {n}: {:.2} ms (step {:.2}, upload {:.1} KiB), peak phases in ms: edit {:.2}, support {:.2}, water {:.2}, rigid {:.2}",
                wall,
                cpu,
                (off.gfx.renderer.uploads.total_bytes - uploaded) as f64 / 1024.,
                c.max_edit_us as f64 / 1000.,
                c.max_support_us as f64 / 1000.,
                c.max_water_us as f64 / 1000.,
                c.max_rigid_us as f64 / 1000.
            );
        }
        if !felled && e.sim.counters.detached_cells > 3000 {
            println!(
                "Axe: {} cells detached at step {steps}, frame {n}, {:.0} ms after input",
                e.sim.counters.detached_cells,
                start.elapsed().as_secs_f64() * 1000.
            );
            felled = true;
            e.mouse(&mut app.demo, MouseButton::Right, false);
            e.camera = Camera::look_at(cut + Vec3::new(4.5, 2., -6.) * m, cut + Vec3::Y * 2. * m, 67.);
        }
        if felled && steps > 180 && e.sim.bodies.iter().all(|b| b.sleeping) {
            break;
        }
    }
    samples.sort_by(f64::total_cmp);
    let p = |q: usize| samples[(samples.len() * q).div_ceil(100) - 1];
    println!(
        "Axe: {} frames, {pending} during background work, median {:.2}, p95 {:.2}, p99 {:.2}, worst {:.2} ms, longest step {peak:.2} ms",
        samples.len(),
        p(50),
        p(95),
        p(99),
        p(100)
    );
    assert!(felled, "axe failed to fell the tree: {}", e.status);
}
