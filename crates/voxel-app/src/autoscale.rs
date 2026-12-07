//! Dynamic resolution: the trace runs at a smaller share of the window when
//! frames take longer than 60 FPS allows, and at a larger one again once
//! they have room (temporal anti-aliasing brings the image back to full
//! size either way). Frames that are slow because of work on the CPU (a heap
//! of pieces tumbling) do not count: a smaller image would not help them.

/// The render scales it moves between, largest first.
const STEPS: [f32; 6] = [1.0, 0.85, 0.75, 0.67, 0.58, 0.5];
/// Slower than this (seconds a frame, averaged) for half a second: smaller.
const SLOW_S: f64 = 1.0 / 52.0;
/// Faster than this for a while: try larger.
const FAST_S: f64 = 1.0 / 57.0;

pub(crate) struct AutoScale {
    /// The largest scale it may use (the configured one).
    pub(crate) max: f32,
    avg: f64,
    slow_for: f64,
    fast_for: f64,
    /// Seconds to wait with room to spare before trying a larger scale;
    /// doubles each time a larger scale turns out too slow.
    backoff: f64,
    /// Seconds since the last step up (a step down soon after it means the
    /// step up did not fit).
    since_up: f64,
    /// The last step up has not been taken back.
    up_held: bool,
}

impl AutoScale {
    pub(crate) fn new(max: f32) -> Self {
        Self { max, avg: 1.0 / 60.0, slow_for: 0.0, fast_for: 0.0, backoff: 3.0, since_up: f64::MAX, up_held: false }
    }

    /// One frame: `frame_s` since the last one, `cpu_s` of it spent on the
    /// CPU (ticks and game logic). Returns the scale to change to, if any.
    pub(crate) fn update(&mut self, current: f32, frame_s: f64, cpu_s: f64) -> Option<f32> {
        let frame_s = frame_s.min(0.25);
        self.avg += 0.15 * (frame_s - self.avg);
        self.since_up += frame_s;
        let cpu_bound = cpu_s > 0.6 * frame_s;
        if self.avg > SLOW_S && !cpu_bound {
            self.slow_for += frame_s;
            self.fast_for = 0.0;
        } else if self.avg < FAST_S {
            self.fast_for += frame_s;
            self.slow_for = 0.0;
        } else {
            self.slow_for = 0.0;
            self.fast_for = 0.0;
        }
        // a step up that held for a while: the next one may come soon again
        if self.up_held && self.since_up > 20.0 {
            self.backoff = 3.0;
        }
        let at = STEPS.iter().position(|s| *s <= current + 1e-3).unwrap_or(STEPS.len() - 1);
        if self.slow_for >= 0.5 && at + 1 < STEPS.len() {
            if self.since_up < 3.0 {
                self.backoff = (self.backoff * 2.0).min(60.0);
            }
            self.up_held = false;
            self.slow_for = 0.0;
            self.fast_for = 0.0;
            return Some(STEPS[at + 1]);
        }
        if self.fast_for >= self.backoff && at > 0 && STEPS[at - 1] <= self.max + 1e-3 {
            self.fast_for = 0.0;
            self.since_up = 0.0;
            self.up_held = true;
            return Some(STEPS[at - 1]);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(a: &mut AutoScale, scale: &mut f32, frame: impl Fn(f32) -> f64, cpu: f64, secs: f64) {
        let mut t = 0.0;
        while t < secs {
            let f = frame(*scale);
            if let Some(s) = a.update(*scale, f, cpu) {
                *scale = s;
            }
            t += f;
        }
    }

    #[test]
    fn steps_down_when_slow_and_back_up_with_room() {
        let mut a = AutoScale::new(1.0);
        let mut scale = 1.0;
        // a GPU that takes 22 ms at full size (time grows with the pixel count)
        let gpu = |s: f32| 0.022 * (s * s) as f64 + 0.002;
        run(&mut a, &mut scale, gpu, 0.002, 10.0);
        assert!((0.75..=0.85).contains(&scale), "{scale}");
        // the view gets cheaper: back to full size
        run(&mut a, &mut scale, |s| 0.010 * (s * s) as f64 + 0.002, 0.002, 30.0);
        assert_eq!(scale, 1.0);
        // slow because of the CPU: stays
        run(&mut a, &mut scale, |_| 0.030, 0.025, 10.0);
        assert_eq!(scale, 1.0);
    }

    #[test]
    fn stays_under_the_configured_scale_and_settles() {
        let mut a = AutoScale::new(0.75);
        let mut scale = 0.75;
        run(&mut a, &mut scale, |_| 1.0 / 60.0, 0.002, 30.0);
        assert_eq!(scale, 0.75);
        // just too slow at 1.0 with vsync, fine at 0.85: tries to go up
        // ever more rarely
        let mut a = AutoScale::new(1.0);
        let mut scale = 0.85;
        let mut ups = 0;
        let mut t = 0.0;
        while t < 120.0 {
            let f = if scale > 0.9 { 1.0 / 30.0 } else { 1.0 / 60.0 };
            if let Some(s) = a.update(scale, f, 0.002) {
                if s > scale {
                    ups += 1;
                }
                scale = s;
            }
            t += f;
        }
        assert!(ups <= 7, "{ups} tries up in two minutes");
    }
}
