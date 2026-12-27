//! How the ticks of the world are laid out over the frames.
//!
//! A frame is never kept waiting for the world. The ticks that come due
//! with it run first, as long as what the last one left to other threads
//! is back ([`papinvox_core::sim::Sim::waits_for`]) and there is time. One
//! that cannot run yet comes after the drawing: the graphics card is busy
//! with the frame before for a while, and the processor would stand by.
//!
//! Who plays does not wait either. The walker takes its steps on the clock,
//! ahead of a world that is late, and is seen between its last two of them,
//! as the moving bodies are.
//!
//! What moves the bodies takes the longest by far when a lot comes down, so a
//! tick is run in two halves ([`papinvox_core::sim::Sim::begin`]): the solver
//! has the bodies between them, on threads of its own, and frames go on.

use crate::engine::Engine;
use crate::Game;
use papinvox_core::sim::{FixedClock, Wait, DT};
use std::time::{Duration, Instant};

/// Another tick runs before the frame if those so far took less than this, s.
const AGAIN_S: f64 = 0.006;
/// A frame stands by for the solver if it took less than this last time, µs.
const SOON_US: u64 = 3000;
/// The rate of a late world is taken over about so many steps of the clock.
const RATE_OVER: f32 = 12.0;
/// So many ticks the world may be late; the time beyond is given up, and it
/// goes slower than the clock.
const MOST_LATE: u32 = 2;

#[derive(Default)]
pub(crate) struct Pace {
    clock: FixedClock,
    /// How far the clock is between the last tick due and the next.
    pub alpha: f32,
    /// Ticks that have come due and did not begin yet.
    late: u32,
    /// Ticks finished since the last frame, and what it shows of them.
    done: u32,
    shown: Shown,
    /// Seconds of simulation given up.
    pub dropped_s: f64,
    /// Seconds in which a tick was due and waited for each [`Wait`].
    pub held_s: [f64; Wait::COUNT],
    /// What the tick that is due waits for, and since when.
    held: Option<(Wait, Instant)>,
    /// There were ticks since the GPU mirror was brought up to date.
    ticked: bool,
}

/// How far the bodies are shown on their way to the last tick.
#[derive(Default)]
struct Shown {
    at: f32,
    /// So many ticks come in the time of one, of late.
    rate: f32,
}

impl Shown {
    /// A frame `steps` of the clock after the last one, with `done` ticks
    /// finished in between. It is `on_time` if no tick is due or under way:
    /// then the clock tells. While the world is late the bodies go on their
    /// way at the rate at which its ticks come, neither back nor by leaps.
    fn next(&mut self, steps: f32, done: u32, on_time: Option<f32>) -> f32 {
        if steps > 0.0 {
            let share = (steps / RATE_OVER).min(1.0);
            self.rate = (self.rate + (done as f32 / steps - self.rate) * share).clamp(0.02, 1.0);
        }
        self.at = on_time.unwrap_or((self.at - done as f32 + steps * self.rate).clamp(0.0, 1.0));
        self.at
    }
}

impl Pace {
    /// `dt` seconds after the last frame: what is due before the next one.
    pub fn begin<G: Game>(&mut self, engine: &mut Engine, game: &mut G, dt: f64) {
        engine.eye_at_tick();
        if engine.paused() {
            // nothing comes due, and nothing is caught up on afterwards
            engine.settle();
            self.late = 0;
            engine.walk_ahead(0, 0);
        } else {
            let given_up = self.clock.dropped_time;
            let (due, alpha) = self.clock.advance(dt * f64::from(engine.controls.time_pace));
            self.alpha = alpha;
            self.late += due;
            let start = Instant::now();
            while self.due(engine) && start.elapsed().as_secs_f64() < AGAIN_S {
                if self.ready(engine) {
                    self.go_on(engine, game);
                } else if engine.sim.begun() && engine.sim.counters.solver_us < SOON_US {
                    std::thread::yield_now();
                } else {
                    break;
                }
            }
            let over = self.late.saturating_sub(MOST_LATE);
            self.late -= over;
            let given_up = self.clock.dropped_time - given_up + f64::from(over) * DT;
            self.dropped_s += given_up;
            engine.walk_ahead(self.late, (given_up / DT).round() as u32);
            let steps = (dt * f64::from(engine.controls.time_pace) / DT) as f32;
            let on_time = (!self.due(engine)).then_some(self.alpha);
            engine.show_world(Some(self.shown.next(steps, std::mem::take(&mut self.done), on_time)));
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
        while self.due(engine) && !engine.paused() {
            if self.ready(engine) {
                self.go_on(engine, game);
            } else if busy() {
                std::thread::sleep(Duration::from_micros(200));
            } else {
                break;
            }
        }
    }

    /// Is there a tick to begin or to finish?
    fn due(&self, engine: &Engine) -> bool {
        self.late > 0 || engine.sim.begun()
    }

    /// Can the tick that is due go on? Keeps account of what it waits for.
    fn ready(&mut self, engine: &mut Engine) -> bool {
        let now = Instant::now();
        let waits = engine.sim.waits_for();
        if let Some((what, since)) = self.held.take() {
            self.held_s[what as usize] += (now - since).as_secs_f64();
        }
        self.held = waits.map(|what| (what, now));
        waits.is_none()
    }

    /// The next half of a tick.
    fn go_on<G: Game>(&mut self, engine: &mut Engine, game: &mut G) {
        if engine.sim.begun() {
            engine.finish_tick();
            self.done += 1;
        } else {
            engine.begin_tick(game);
            self.late -= 1;
        }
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

    /// What moves is seen to move on, never back and never by a leap, while
    /// the solver takes longer and longer for a tick and when it is over.
    #[test]
    fn bodies_glide_while_the_world_is_late() {
        for hz in [60.0, 144.0, 40.0_f32] {
            for frames in [1, 2, 3, 5] {
                let (mut shown, mut done, mut due, mut clock) = (Shown::default(), 0, 0, 0.0_f32);
                let mut seen = vec![];
                for k in 0..360 {
                    let before = clock.floor();
                    clock += 60.0 / hz;
                    let calm = !(120..240).contains(&k);
                    // (two ticks at most are caught up on in a frame)
                    due = (due + (clock.floor() - before) as u32).min(2);
                    let new = if calm { due } else { due.min(u32::from(k % frames == 0)) };
                    due -= new;
                    done += new;
                    let at = shown.next(60.0 / hz, new, calm.then_some(clock.fract()));
                    seen.push(done as f32 + at);
                }
                let steps: Vec<f32> = seen.windows(2).map(|w| w[1] - w[0]).collect();
                let most = (60.0 / hz).ceil() + 1.0;
                assert!(steps.iter().all(|s| (-1e-4..most).contains(s)), "{hz} Hz, a tick in {frames} frames: {steps:?}");
                // evenly, once its rate is known
                let late = &steps[200..238];
                let mean = late.iter().sum::<f32>() / late.len() as f32;
                let rate = (1.0 / frames as f32).min(60.0 / hz);
                assert!((mean - rate).abs() < 0.1 * rate, "{hz} Hz, a tick in {frames} frames: {mean} of {rate}");
                assert!(late.iter().all(|s| (s - mean).abs() < 0.5 * mean), "{hz} Hz, a tick in {frames} frames: {late:?}");
            }
        }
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
