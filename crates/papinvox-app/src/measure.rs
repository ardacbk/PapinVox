//! Frame times of a running game, measured off screen at the window's pace
//! ([`Offscreen::live_frame`]).

use std::time::Instant;

use papinvox_core::VOXEL_M;
use papinvox_render::PassTimes;

use crate::{Config, Engine, Game, KeyCode, MouseButton, Offscreen, Tool};

/// Play the scene of `e` on foot at 1920 × 1080 and full resolution, and
/// print what [`Offscreen::measure`] saw: standing, a full turn, running
/// over new land, digging.
pub fn benchmark<G: Game>(e: &mut Engine, game: &mut G, config: &Config) -> Result<(), String> {
    e.saves.autosave_minutes = 0.0;
    e.input.captured = true;
    e.walk_from_camera();
    e.wait_lod();
    let config = Config { render_scale: 1.0, auto_scale: false, ..config.clone() };
    let mut gpu = Offscreen::new(e, (1920, 1080), &config)?;
    println!("{} at 1920x1080, {} cm voxels, {:?} seed {}", e.gpu_info.adapter, 100.0 * VOXEL_M, e.origin.scene, e.origin.seed);
    // the first frames draw the whole sun map and fill the history
    gpu.measure(e, game, 3.0, |_, _, _| {});
    println!("standing: {}", gpu.measure(e, game, 5.0, |_, _, _| {}));
    let yaw = e.camera.yaw;
    println!("turning: {}", gpu.measure(e, game, 8.0, |e, _, t| e.camera.yaw = yaw + t / 8.0 * std::f32::consts::TAU));
    let run = gpu.measure(e, game, 20.0, |e, _, _| {
        e.input.set_key(KeyCode::KeyW, true);
        e.input.set_key(KeyCode::ShiftLeft, true);
    });
    e.input.set_key(KeyCode::KeyW, false);
    e.input.set_key(KeyCode::ShiftLeft, false);
    println!("running over new land: {run}");
    // a tunnel into the ground ahead, turning
    e.equip_tool(Tool::Sculpt);
    e.camera.pitch = -0.6;
    e.mouse(game, MouseButton::Left, true);
    println!("digging: {}", gpu.measure(e, game, 8.0, |e, _, t| e.camera.yaw = yaw + (t * 0.7).sin()));
    e.mouse(game, MouseButton::Left, false);
    Ok(())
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
    /// The slowest tick, and the slowest of each of its parts (µs): edits,
    /// support, water, bodies, land.
    pub tick_us: [u64; 6],
    /// The most uploaded in a frame (bytes).
    pub upload: u64,
}

impl Frames {
    pub fn fps(&self) -> f64 {
        self.ms.len() as f64 / self.seconds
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
        let g = &self.gpu;
        let part = |v: Option<f64>| v.unwrap_or(0.0);
        let (primary, shading) = (part(g.primary), part(g.shading));
        writeln!(
            f,
            "  GPU ms: trace {:.1} (primary {primary:.1}, shading {shading:.1}) effects {:.1} TAA {:.1} blit {:.1}",
            g.trace, g.particles, g.taa, g.blit
        )?;
        let [all, edit, support, water, rigid, land] = self.tick_us.map(|us| us as f64 / 1000.0);
        write!(
            f,
            "  {} ticks, dropped {:.2} s, slowest {all:.1} ms (edits {edit:.1} support {support:.1} water {water:.1} bodies {rigid:.1} land {land:.1}); upload up to {} KiB",
            self.ticks,
            self.dropped_s,
            self.upload / 1024
        )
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
        let c = &mut e.sim.counters;
        (c.max_tick_us, c.max_edit_us, c.max_support_us, c.max_water_us, c.max_rigid_us, c.max_stream_us) = (0, 0, 0, 0, 0, 0);
        let first_tick = e.sim.tick;
        self.reset_clock();
        let start = Instant::now();
        while start.elapsed().as_secs_f32() < seconds {
            let begin = Instant::now();
            drive(e, game, start.elapsed().as_secs_f32());
            out.dropped_s += self.live_frame(e, game);
            out.host_ms += begin.elapsed().as_secs_f64() * 1000.0;
            out.upload = out.upload.max(e.gpu_info.upload_bytes);
            if let Some(t) = self.gfx.renderer.pass_times(&self.gfx.device) {
                timed += 1;
                let add = |sum: &mut Option<f64>, v: Option<f64>| *sum = Some(sum.unwrap_or(0.0) + v.unwrap_or(0.0));
                add(&mut out.gpu.primary, t.primary);
                add(&mut out.gpu.shading, t.shading);
                out.gpu.trace += t.trace;
                out.gpu.particles += t.particles;
                out.gpu.taa += t.taa;
                out.gpu.blit += t.blit;
            }
            // frame N+1 is prepared while the graphics card finishes N
            if let Some(id) = previous.replace(self.gfx.queue.submit([])) {
                self.gfx.device.poll(wgpu::Maintain::WaitForSubmissionIndex(id));
            }
            out.ms.push(begin.elapsed().as_secs_f64() * 1000.0);
        }
        out.seconds = start.elapsed().as_secs_f64();
        out.ticks = e.sim.tick - first_tick;
        let c = &e.sim.counters;
        out.tick_us = [c.max_tick_us, c.max_edit_us, c.max_support_us, c.max_water_us, c.max_rigid_us, c.max_stream_us];
        out.host_ms /= out.ms.len() as f64;
        out.ms.sort_by(f64::total_cmp);
        let g = &mut out.gpu;
        for v in [&mut g.trace, &mut g.particles, &mut g.taa, &mut g.blit].into_iter().chain(g.primary.as_mut()).chain(g.shading.as_mut()) {
            *v /= f64::from(timed.max(1));
        }
        out
    }
}
