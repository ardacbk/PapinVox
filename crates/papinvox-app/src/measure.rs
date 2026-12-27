//! Frame times of a running game, measured off screen at the window's pace
//! ([`Offscreen::live_frame`]).

use std::time::Instant;

use std::sync::Arc;

use glam::{IVec3, Vec3};
use papinvox_core::cast::Cast;
use papinvox_core::material::ids;
use papinvox_core::sim::{Command, WORK_SHARE};
use papinvox_core::world::BRICK;
use papinvox_core::{RES, VOXEL_M};
use papinvox_render::PassTimes;

use crate::{Config, Engine, Game, KeyCode, LiveFrame, MouseButton, Offscreen, Tool};

/// Play the scene of `e` on foot at 1920 × 1080 and full resolution, and
/// print what [`Offscreen::measure`] saw: standing, a full turn, running
/// over new land, digging, felling one tree after the other, a tower that
/// goes up and is taken back in turn. `only` picks the parts whose name it
/// is in.
pub fn benchmark<G: Game>(e: &mut Engine, game: &mut G, config: &Config, only: Option<&str>) -> Result<(), String> {
    e.saves.autosave_minutes = 0.0;
    e.input.captured = true;
    e.walk_from_camera();
    e.wait_lod();
    let config = Config { render_scale: 1.0, auto_scale: false, ..config.clone() };
    let mut gpu = Offscreen::new(e, (1920, 1080), &config)?;
    println!("{} at 1920x1080, {} cm voxels, {:?} seed {}", e.gpu_info.adapter, 100.0 * VOXEL_M, e.origin.scene, e.origin.seed);
    // the first frames draw the whole sun map and fill the history
    gpu.measure(e, game, 3.0, |_, _, _| {});
    let yaw = e.camera.yaw;
    for part in ["standing", "turning", "running over new land", "digging", "felling", "building"] {
        if only.is_some_and(|name| !part.contains(name)) {
            continue;
        }
        let frames = match part {
            "standing" => gpu.measure(e, game, 5.0, |_, _, _| {}),
            "turning" => gpu.measure(e, game, 8.0, |e, _, t| e.camera.yaw = yaw + t / 8.0 * std::f32::consts::TAU),
            "felling" => {
                let mut feller = Feller::new(e);
                let frames = gpu.measure(e, game, 25.0, |e, g, _| feller.work(e, g));
                e.mouse(game, MouseButton::Right, false);
                println!("felling: {} trees down", feller.felled);
                frames
            }
            "building" => {
                e.fly();
                (e.camera.yaw, e.camera.pitch) = (yaw, 0.1);
                let foot = e.camera.pos + e.camera.forward().with_y(0.0).normalize() * 14.0 * Engine::cells_per_metre();
                raise(e, tower(foot.as_ivec3() - IVec3::Y * 20 * RES));
                let (mut up, mut since, mut turns) = (true, 0.0, 0);
                let frames = gpu.measure(e, game, 12.0, |e, _, t| {
                    if e.sim.at_work() {
                        since = t;
                    } else if t - since > 0.5 {
                        up = if up { !e.undo_last() } else { e.redo_last() };
                        turns += 1;
                    }
                });
                let (bricks, kept) = (tower(IVec3::ZERO).parts().len(), e.sim.undo_bytes() >> 20);
                println!("building: a tower of {bricks} bricks, up and down {turns} times, {kept} MiB kept for undo");
                frames
            }
            "digging" => {
                // a tunnel into the ground ahead, turning
                e.equip_tool(Tool::Sculpt);
                e.camera.pitch = -0.6;
                e.mouse(game, MouseButton::Left, true);
                let frames = gpu.measure(e, game, 8.0, |e, _, t| e.camera.yaw = yaw + (t * 0.7).sin());
                e.mouse(game, MouseButton::Left, false);
                frames
            }
            _ => {
                let run = |e: &mut Engine, on| [KeyCode::KeyW, KeyCode::ShiftLeft].map(|k| e.input.set_key(k, on));
                // (where something stands in the way it turns off)
                let (mut was, mut since) = (e.camera.pos, 0.0);
                let frames = gpu.measure(e, game, 20.0, |e, _, t| {
                    run(e, true);
                    if t - since > 0.5 {
                        if e.camera.pos.distance(was) * VOXEL_M < 0.5 {
                            e.camera.yaw += 0.9;
                        }
                        (was, since) = (e.camera.pos, t);
                    }
                });
                run(e, false);
                frames
            }
        };
        println!("{part}: {frames}");
    }
    Ok(())
}

/// A round tower of brick 10 m wide and 7 m high round `at`, with a floor of
/// planks every 2.5 m.
fn tower(at: IVec3) -> Cast {
    let at = at.div_euclid(IVec3::splat(BRICK));
    let (wide, high) = (50 * RES / BRICK, 70 * RES / BRICK);
    let bricks: Vec<_> = (0..high).flat_map(|y| (-wide..wide).flat_map(move |z| (-wide..wide).map(move |x| at + IVec3::new(x, y, z)))).collect();
    Cast::draw(&bricks, |b, out| {
        for i in 0..BRICK * BRICK * BRICK {
            let l = IVec3::new(i % BRICK, i / BRICK % BRICK, i / (BRICK * BRICK));
            let p = (b - at) * BRICK + l;
            let far = ((p.x * p.x + p.z * p.z) as f32).sqrt() / (10 * RES) as f32;
            let (course, side) = (p.y.rem_euclid(RES) == 0, (p.x + p.z + p.y / RES * RES).rem_euclid(2 * RES) == 0);
            if (4.5..5.0).contains(&far) {
                out.set(l, if course || side { ids::STONE } else { ids::BRICK });
            } else if far < 4.5 && p.y % (25 * RES) < 2 * RES {
                out.set(l, ids::PLANKS);
            }
        }
    })
}

/// Have it go up as one edit, the lowest first.
fn raise(e: &mut Engine, cast: Cast) {
    let mark = e.history.len();
    let part = |cast| Command::Raise { op_id: e.next_op(), cast: Arc::new(cast) };
    let work: Vec<_> = cast.slices(WORK_SHARE, |b| b.y).into_iter().map(part).collect();
    e.history.extend(work.iter().filter_map(Command::op_id));
    e.group_since(mark);
    e.sim.submit_work(work);
}

/// Fells the trees round where it began, one after the other: the next is cut
/// while the last still falls.
struct Feller {
    /// Trunks at breast height still to be cut (global cells), the next last.
    trunks: Vec<Vec3>,
    felled: usize,
}

impl Feller {
    fn new(e: &Engine) -> Self {
        let metre = Engine::cells_per_metre();
        let world = &e.sim.world;
        let feet = e.camera.pos - Vec3::Y * 1.6 * metre;
        // rings outwards, the ground looked for under the crowns
        let mut trunks: Vec<Vec3> = vec![];
        for k in 0..60_000 {
            let (a, d) = (k as f32 * 2.399_963, 0.2 * metre * (k as f32).sqrt());
            let at = feet + Vec3::new(a.cos(), 0.0, a.sin()) * d;
            let ground = |p: &Vec3| papinvox_core::field::terrain(world.material(p.floor().as_ivec3()));
            let Some(ground) = (-60..60).rev().map(|dm| at + Vec3::Y * dm as f32 * 0.1 * metre).find(ground) else { continue };
            let wood = |up: f32| papinvox_core::field::timber(world.material((ground + Vec3::Y * up * metre).floor().as_ivec3()));
            let breast = ground + Vec3::Y * 1.1 * metre;
            if [0.6, 1.1, 1.8, 2.4].into_iter().all(wood) && trunks.iter().all(|t| t.distance(breast) > 1.5 * metre) {
                trunks.push(breast);
            }
        }
        println!("felling: {} trees within {:.0} m", trunks.len(), 0.2 * 60_000f32.sqrt());
        trunks.reverse();
        Self { trunks, felled: 0 }
    }

    fn work<G: Game>(&mut self, e: &mut Engine, game: &mut G) {
        if e.axe_rests() || e.tool() != Tool::Axe {
            // the trunk broke: on to the next
            e.mouse(game, MouseButton::Right, false);
            self.felled += usize::from(e.axe_rests());
            let Some(trunk) = self.trunks.pop() else { return };
            let metre = Engine::cells_per_metre();
            e.fly();
            let from = trunk + Vec3::new(1.5, 0.5, 0.0) * metre;
            (e.camera.pos, e.camera.yaw, e.camera.pitch) = {
                let c = papinvox_render::Camera::look_at(from, trunk, e.camera.fov_y.to_degrees());
                (c.pos, c.yaw, c.pitch)
            };
            e.equip_tool(Tool::Axe);
            e.mouse(game, MouseButton::Right, true);
        }
    }
}

/// What [`Offscreen::measure`] saw. Its text is a line each for the frames,
/// the graphics card and the simulation.
#[derive(Clone, Debug, Default)]
pub struct Frames {
    /// Frame times (ms), shortest first.
    pub ms: Vec<f64>,
    /// Seconds the run took, and the mean processor time of a frame (ms).
    pub seconds: f64,
    pub host_ms: f64,
    /// Mean time of the passes (ms); zero without timer queries.
    pub gpu: PassTimes,
    /// Simulation ticks run, and the seconds of them that were dropped.
    pub ticks: u64,
    pub dropped_s: f64,
    /// Seconds a tick was due and waited for other threads
    /// ([`LiveFrame::held_s`]).
    pub held_s: [f64; papinvox_core::sim::Wait::COUNT],
    /// The slowest tick, and the slowest of each of its parts (µs): edits,
    /// support, water, bodies, land.
    pub tick_us: [u64; 6],
    /// The same of a tick in the mean.
    pub mean_us: [u64; 6],
    /// What the solver took to move the bodies of a tick on its own threads,
    /// in the mean (µs). No frame waits for it.
    pub solver_us: u64,
    /// The most columns of water that were stepped, and moving bodies.
    pub columns: usize,
    pub bodies: usize,
    /// What the water's part of a tick took on its own threads (µs), in the
    /// mean and at most.
    pub water_us: [u64; 2],
    /// The time between two blows of the axe over what one takes, where the
    /// button was held: 1 if it keeps its beat.
    pub blows: Vec<f64>,
    /// The most uploaded in a frame (bytes).
    pub upload: u64,
    /// The longest frames, the longest first.
    pub worst: Vec<Hitch>,
    /// Where the graphics card had most to do, the most first.
    pub heaviest: Vec<View>,
}

/// One long frame and what it waited for.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hitch {
    /// Seconds into the run, and how long the frame took (ms).
    pub at_s: f32,
    pub ms: f64,
    /// Of that, what the processor did, and the wait for the graphics card
    /// after it (ms).
    pub host: LiveFrame,
    pub wait_ms: f64,
    /// As [`Frames::tick_us`], for the ticks of this frame.
    pub tick_us: [u64; 6],
}

/// What was looked at when the graphics card took long over it.
#[derive(Clone, Copy, Debug, Default)]
pub struct View {
    /// Seconds into the run.
    pub at_s: f32,
    /// Where the eye was (m) and looked (degrees).
    pub eye: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub gpu: PassTimes,
}

/// How many of the longest frames and of the heaviest views [`Frames`] keeps,
/// and how far apart those are (s).
const WORST: usize = 5;
const APART_S: f32 = 0.5;

/// The passes of a frame (ms), by name.
fn passes(g: &PassTimes) -> String {
    let part = |v: Option<f64>| v.unwrap_or(0.0);
    format!(
        "trace {:.1} (before {:.1}, primary {:.1}, shading {:.1}, after {:.1}) effects {:.1} glass {:.1} water {:.1} TAA {:.1} blit {:.1}",
        g.trace,
        part(g.before),
        part(g.primary),
        part(g.shading),
        part(g.after),
        g.particles,
        g.glass,
        g.water,
        g.taa,
        g.blit
    )
}

impl Hitch {
    /// Parts of the slowest tick, and whichever of them took over a
    /// millisecond.
    fn tick(&self) -> String {
        let [all, parts @ ..] = self.tick_us;
        let named = ["edits", "support", "water", "bodies", "land"].into_iter().zip(parts).filter(|p| p.1 >= 1000);
        let parts: String = named.map(|(name, us)| format!(" {name} {:.1}", us as f64 / 1000.0)).collect();
        format!("{:.1}{parts}", all as f64 / 1000.0)
    }
}

impl Frames {
    pub fn fps(&self) -> f64 {
        self.ms.len() as f64 / self.seconds
    }

    /// Keep `view` if it is among the heaviest, and the heaviest around it.
    fn look_at(&mut self, view: View) {
        let near = |v: &View| (v.at_s - view.at_s).abs() < APART_S;
        if self.heaviest.iter().any(|v| near(v) && v.gpu.total() >= view.gpu.total()) {
            return;
        }
        self.heaviest.retain(|v| !near(v));
        let place = self.heaviest.partition_point(|v| v.gpu.total() >= view.gpu.total());
        self.heaviest.insert(place, view);
        self.heaviest.truncate(WORST);
    }

    /// The frame time (ms) that `percent` of the frames kept below.
    pub fn percentile(&self, percent: usize) -> f64 {
        self.ms.get(self.ms.len().saturating_sub(1) * percent / 100).copied().unwrap_or(0.0)
    }
}

impl std::fmt::Display for Frames {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let p = |q| self.percentile(q);
        writeln!(f, "{:.1} FPS, frames p50 {:.1} p95 {:.1} p99 {:.1} ms, host {:.1} ms", self.fps(), p(50), p(95), p(99), self.host_ms)?;
        writeln!(f, "  GPU ms: {}", passes(&self.gpu))?;
        let parts = |us: [u64; 6]| {
            let [all, edit, support, water, rigid, land] = us.map(|us| us as f64 / 1000.0);
            format!("{all:.1} ms (edits {edit:.1} support {support:.1} water {water:.1} bodies {rigid:.1} land {land:.1})")
        };
        write!(
            f,
            "  {} ticks of {}, slowest {}, dropped {:.2} s; up to {} columns of water, {} bodies, {} KiB uploaded",
            self.ticks,
            parts(self.mean_us),
            parts(self.tick_us),
            self.dropped_s,
            self.columns,
            self.bodies,
            self.upload / 1024
        )?;
        let [water, land, search, parts, strain, bodies] = self.held_s;
        let [mean, most] = self.water_us.map(|us| us as f64 / 1000.0);
        write!(f, "\n  water {mean:.1} ms a tick, at most {most:.1}; ticks due waited {water:.2} s for it, {land:.2} s for land, {search:.2} s for the search, {parts:.2} s for loose parts, {strain:.2} s for loads, {bodies:.2} s for the solver ({:.1} ms a tick)", self.solver_us as f64 / 1000.0)?;
        if !self.blows.is_empty() {
            let at = |q: usize| self.blows[(self.blows.len() - 1) * q / 100];
            write!(
                f,
                "\n  {} blows of the axe, the time between two over what it takes: p50 {:.2} p95 {:.2} most {:.2}",
                self.blows.len(),
                at(50),
                at(95),
                at(100)
            )?;
        }
        for h in &self.worst {
            let (host, tick) = (&h.host, h.tick());
            write!(
                f,
                "\n    {:.1} ms at {:.1} s: ticks {:.1} (slowest {tick}), frame {:.1}, draw {:.1}, later ticks {:.1}, GPU wait {:.1}",
                h.ms, h.at_s, host.ticks_ms, host.frame_ms, host.draw_ms, host.after_ms, h.wait_ms
            )?;
            if host.dropped_s > 0.0 {
                write!(f, ", dropped {:.0} ms", host.dropped_s * 1000.0)?;
            }
        }
        for v in &self.heaviest {
            let Vec3 { x, y, z } = v.eye;
            write!(f, "\n    GPU {:.1} ms at {:.1} s ({x:.1}, {y:.1}, {z:.1}) m {:.0}° {:.0}°: {}", v.gpu.total(), v.at_s, v.yaw, v.pitch, passes(&v.gpu))?;
        }
        Ok(())
    }
}

impl Offscreen {
    /// Run the game for `seconds` as in a window and time its frames.
    /// `drive` is called before each with the time since the start: it
    /// moves the player, the camera or the scene.
    pub fn measure<G: Game>(&mut self, e: &mut Engine, game: &mut G, seconds: f32, mut drive: impl FnMut(&mut Engine, &mut G, f32)) -> Frames {
        let mut out = Frames::default();
        let mut timed = 0;
        let mut previous = None;
        let mut blow = None;
        let first_tick = e.sim.tick;
        let (spent, solved) = (e.sim.counters.spent_us, e.sim.counters.solved_us);
        // (as urgent as the thread of a window is, and nothing left to draw)
        papinvox_core::crew::frame_thread();
        self.gfx.device.poll(wgpu::Maintain::Wait);
        self.reset_clock();
        let start = Instant::now();
        while start.elapsed().as_secs_f32() < seconds {
            let begin = Instant::now();
            let at_s = start.elapsed().as_secs_f32();
            let c = &mut e.sim.counters;
            (c.max_tick_us, c.max_edit_us, c.max_support_us, c.max_water_us, c.max_rigid_us, c.max_stream_us) = (0, 0, 0, 0, 0, 0);
            drive(e, game, at_s);
            let host = self.live_frame(e, game);
            match (e.last_blow().filter(|_| !e.axe_rests()), blow) {
                (Some((tick, _)), Some((was, _, _))) if tick == was => {}
                (Some((tick, due)), was) => {
                    let now = Instant::now();
                    out.blows.extend(was.map(|(_, at, takes): (u64, Instant, f64)| (now - at).as_secs_f64() / takes));
                    blow = Some((tick, now, due));
                }
                (None, _) => blow = None,
            }
            out.dropped_s += host.dropped_s;
            out.held_s.iter_mut().zip(host.held_s).for_each(|(sum, s)| *sum += s);
            let host_ms = begin.elapsed().as_secs_f64() * 1000.0 - host.after_ms;
            out.host_ms += host_ms;
            out.upload = out.upload.max(e.gpu_info.upload_bytes);
            let water = e.sim.sight.stats;
            out.columns = out.columns.max(water.columns);
            out.water_us = [out.water_us[0] + water.step_us, out.water_us[1].max(water.step_us)];
            out.bodies = out.bodies.max(e.sim.bodies.iter().filter(|b| !b.sleeping).count());
            if let Some(t) = self.gfx.renderer.pass_times(&self.gfx.device) {
                timed += 1;
                let add = |sum: &mut Option<f64>, v: Option<f64>| *sum = Some(sum.unwrap_or(0.0) + v.unwrap_or(0.0));
                add(&mut out.gpu.primary, t.primary);
                add(&mut out.gpu.shading, t.shading);
                add(&mut out.gpu.before, t.before);
                add(&mut out.gpu.after, t.after);
                out.gpu.trace += t.trace;
                out.gpu.particles += t.particles;
                out.gpu.glass += t.glass;
                out.gpu.water += t.water;
                out.gpu.taa += t.taa;
                out.gpu.blit += t.blit;
                let c = &e.camera;
                out.look_at(View { at_s, eye: c.pos * VOXEL_M, yaw: c.yaw.to_degrees(), pitch: c.pitch.to_degrees(), gpu: t });
            }
            // frame N+1 is prepared while the graphics card finishes N
            if let Some(id) = previous.replace(self.gfx.queue.submit([])) {
                self.gfx.device.poll(wgpu::Maintain::WaitForSubmissionIndex(id));
            }
            let ms = begin.elapsed().as_secs_f64() * 1000.0;
            out.ms.push(ms);
            let c = &e.sim.counters;
            let tick_us = [c.max_tick_us, c.max_edit_us, c.max_support_us, c.max_water_us, c.max_rigid_us, c.max_stream_us];
            for (most, us) in out.tick_us.iter_mut().zip(tick_us) {
                *most = us.max(*most);
            }
            let place = out.worst.partition_point(|h| h.ms >= ms);
            out.worst.insert(place, Hitch { at_s, ms, host, wait_ms: ms - host_ms - host.after_ms, tick_us });
            out.worst.truncate(WORST);
        }
        out.seconds = start.elapsed().as_secs_f64();
        out.ticks = e.sim.tick - first_tick;
        out.mean_us = std::array::from_fn(|k| (e.sim.counters.spent_us[k] - spent[k]) / out.ticks.max(1));
        out.solver_us = (e.sim.counters.solved_us - solved) / out.ticks.max(1);
        out.host_ms /= out.ms.len() as f64;
        out.water_us[0] /= out.ms.len() as u64;
        out.ms.sort_by(f64::total_cmp);
        out.blows.sort_by(f64::total_cmp);
        let g = &mut out.gpu;
        let inside = [&mut g.before, &mut g.primary, &mut g.shading, &mut g.after].into_iter().flatten();
        for v in [&mut g.trace, &mut g.particles, &mut g.glass, &mut g.water, &mut g.taa, &mut g.blit].into_iter().chain(inside) {
            *v /= f64::from(timed.max(1));
        }
        out
    }
}
