//! How the ticks of the world are laid out over the frames.
//!
//! A frame is never kept waiting for the world. The ticks that come due
//! with it run first, as long as what the last one left to other threads
//! is back ([`papinvox_core::sim::Sim::step_ready`]) and there is time. One
//! that cannot run yet comes after the drawing: the graphics card is busy
//! with the frame before for a while, and the processor would stand by.
//!
//! Who plays does not wait either. The walker takes its steps on the clock,
//! ahead of a world that is late, and is seen between its last two of them,
//! as the moving bodies are.

use crate::engine::Engine;
use crate::Game;
use papinvox_core::sim::{FixedClock, Wait, DT};
use std::time::{Duration, Instant};

/// Another tick runs before the frame if those so far took less than this, s.
const AGAIN_S: f64 = 0.006;
/// So many ticks the world may be late; the time beyond is given up, and it
/// goes slower than the clock.
const MOST_LATE: u32 = 2;

#[derive(Default)]
pub(crate) struct Pace {
    clock: FixedClock,
    /// How far the clock is between the last tick due and the next.
    pub alpha: f32,
    /// Ticks that have come due and did not run yet.
    late: u32,
    /// Seconds of simulation given up.
    pub dropped_s: f64,
    /// Seconds in which a tick was due and waited for each [`Wait`].
    pub held_s: [f64; 4],
    /// What the tick that is due waits for, and since when.
    held: Option<(Wait, Instant)>,
    /// There were ticks since the GPU mirror was brought up to date.
    ticked: bool,
}

impl Pace {
    /// `dt` seconds after the last frame: what is due before the next one.
    pub fn begin<G: Game>(&mut self, engine: &mut Engine, game: &mut G, dt: f64) {
        engine.eye_at_tick();
        if engine.paused() {
            // nothing comes due, and nothing is caught up on afterwards
            self.late = 0;
            engine.walk_ahead(0, 0);
        } else {
            let given_up = self.clock.dropped_time;
            let (due, alpha) = self.clock.advance(dt * f64::from(engine.controls.time_pace));
            self.alpha = alpha;
            self.late += due;
            let start = Instant::now();
            while self.late > 0 && self.ready(engine) {
                self.tick(engine, game);
                if start.elapsed().as_secs_f64() > AGAIN_S {
                    break;
                }
            }
            let over = self.late.saturating_sub(MOST_LATE);
            self.late -= over;
            let given_up = self.clock.dropped_time - given_up + f64::from(over) * DT;
            self.dropped_s += given_up;
            engine.walk_ahead(self.late, (given_up / DT).round() as u32);
        }
        if std::mem::take(&mut self.ticked) {
            engine.sync_grid();
        }
        engine.eye_between(self.alpha);
    }

    /// After a frame was handed over: the ticks it did not wait for. `busy`:
    /// is the graphics card still at the one before?
    pub fn after<G: Game>(&mut self, engine: &mut Engine, game: &mut G, busy: impl Fn() -> bool) {
        engine.eye_at_tick();
        while self.late > 0 && !engine.paused() {
            if self.ready(engine) {
                self.tick(engine, game);
            } else if busy() {
                std::thread::sleep(Duration::from_micros(200));
            } else {
                break;
            }
        }
    }

    /// Can the tick that is due run? Keeps account of what it waits for.
    fn ready(&mut self, engine: &mut Engine) -> bool {
        let now = Instant::now();
        let waits = engine.sim.waits_for();
        if let Some((what, since)) = self.held.take() {
            self.held_s[what as usize] += (now - since).as_secs_f64();
        }
        self.held = waits.map(|what| (what, now));
        waits.is_none()
    }

    fn tick<G: Game>(&mut self, engine: &mut Engine, game: &mut G) {
        engine.tick(game);
        self.late -= 1;
        self.ticked = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_core::world::World;

    fn empty() -> Engine {
        let mut e = Engine::with_chunks(World::with_chunks(glam::IVec3::ONE), glam::IVec3::ONE);
        e.input.captured = true;
        e
    }

    /// A quarter of the pace is a quarter of the ticks, and of the time the
    /// sparks and the water rings go by.
    #[test]
    fn slow_motion_slows_everything_alike() {
        let ticks = |pace: f32| {
            let mut e = empty();
            e.controls.time_pace = pace;
            let (mut clock, mut shown) = (Pace::default(), 0.0);
            for _ in 0..120 {
                clock.begin(&mut e, &mut (), 1.0 / 60.0);
                e.frame(&mut (), 1.0 / 60.0);
                shown += e.settings.dt;
                clock.after(&mut e, &mut (), || true);
            }
            (e.sim.tick, shown)
        };
        let ((all, time), (slow, slow_time)) = (ticks(1.0), ticks(0.25));
        assert!((119..=120).contains(&all) && (29..=30).contains(&slow), "{all} ticks, {slow} slowed");
        assert!((time - 2.0).abs() < 1e-3 && (slow_time - 0.5).abs() < 1e-3, "{time} s, {slow_time} s");
    }

    /// Whatever the frames come at, and however late the world is, the eye
    /// moves on evenly.
    #[test]
    fn the_eye_glides_at_any_frame_rate() {
        for (hz, late) in [(144.0, false), (55.0, false), (55.0, true), (37.0, false), (24.0, true)] {
            let mut e = empty();
            e.input.set_key(crate::KeyCode::KeyW, true);
            let mut clock = Pace::default();
            let mut at = vec![];
            for frame in 0..60 {
                clock.begin(&mut e, &mut (), 1.0 / hz);
                at.push(e.camera.pos);
                // (a world that is late has a free moment now and then)
                clock.after(&mut e, &mut (), || !late || frame % 7 == 0);
            }
            let steps: Vec<f32> = at.windows(2).skip(4).map(|w| w[0].distance(w[1])).collect();
            let mean = steps.iter().sum::<f32>() / steps.len() as f32;
            assert!(mean > 0.0);
            assert!(steps.iter().all(|s| (s - mean).abs() < 0.02 * mean), "at {hz} Hz, late {late}: {steps:?}");
        }
    }
}
