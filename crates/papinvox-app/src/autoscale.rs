//! Dynamic resolution: the trace runs at a smaller share of the window when
//! frames take longer than 60 FPS allows, and at a larger one again once
//! they have room (temporal anti-aliasing brings the image back to full
//! size either way). Frames that are slow because of work on the CPU (a heap
//! of pieces tumbling) do not count: a smaller image would not help them.
//!
//! With GPU timestamps it goes by the GPU's own time for a frame instead:
//! waiting for the display (vsync) then does not look like a slow frame,
//! and a step up is taken only when the larger image is expected to fit.

/// The render scales it moves between, largest first.
// Keep fine edges readable in motion. Lower fixed scales remain available.
const STEPS: [f32; 3] = [1.0, 0.85, 0.75];
/// Slower than this (seconds a frame, averaged) for half a second: smaller.
const SLOW_S: f64 = 1.0 / 52.0;
/// Faster than this for a while: try larger.
const FAST_S: f64 = 1.0 / 57.0;

/// GPU time a frame may take, as a share of the frame time aimed at: more
/// than this for half a second and the scale goes down.
const GPU_SLOW: f64 = 0.92;
/// A step up is taken when the larger image is expected (time grows with
/// the pixel count) to take less than this share.
const GPU_FAST: f64 = 0.82;

pub(crate) struct AutoScale {
    /// The largest scale it may use (the configured one).
    pub(crate) max: f32,
    /// Seconds a frame may take (1 / the frame rate aimed at).
    pub(crate) target_s: f64,
    avg: f64,
    /// Averages of the GPU time that grows with the traced pixels and of
    /// the rest (passes at the window's size).
    avg_gpu: Option<(f64, f64)>,
    /// GPU times still to skip after a change of scale: they are a few
    /// frames old and would be of the old size.
    settle: u32,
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
        Self {
            max,
            target_s: 1.0 / 60.0,
            avg: 1.0 / 60.0,
            avg_gpu: None,
            settle: 0,
            slow_for: 0.0,
            fast_for: 0.0,
            backoff: 3.0,
            since_up: f64::MAX,
            up_held: false,
        }
    }

    /// One frame: `frame_s` since the last one, `cpu_s` of it spent on the
    /// CPU (ticks and game logic), `gpu_s` the GPU's time for a recent frame
    /// when it is known: the part that grows with the traced pixels and
    /// the rest. Returns the scale to change to, if any.
    pub(crate) fn update(&mut self, current: f32, frame_s: f64, cpu_s: f64, gpu_s: Option<(f64, f64)>) -> Option<f32> {
        let frame_s = frame_s.min(0.25);
        self.avg += 0.15 * (frame_s - self.avg);
        self.since_up += frame_s;
        let at = STEPS.iter().position(|s| *s <= current + 1e-3).unwrap_or(STEPS.len() - 1);
        if gpu_s.is_some() && self.settle > 0 {
            self.settle -= 1;
            return None;
        }
        let (slow, fast) = match gpu_s {
            Some((scaled, fixed)) => {
                let avg = self.avg_gpu.get_or_insert((scaled, fixed));
                avg.0 += 0.15 * (scaled.min(0.25) - avg.0);
                avg.1 += 0.15 * (fixed.min(0.25) - avg.1);
                let larger = if at > 0 { STEPS[at - 1] } else { current };
                let grow = (larger as f64 / current.max(0.1) as f64).powi(2);
                (avg.0 + avg.1 > GPU_SLOW * self.target_s, avg.0 * grow + avg.1 < GPU_FAST * self.target_s)
            }
            None => {
                // by the frame time: the 60 FPS thresholds scaled to the target
                let k = self.target_s * 60.0;
                (self.avg > SLOW_S * k && cpu_s <= 0.6 * frame_s, self.avg < FAST_S * k)
            }
        };
        if slow {
            self.slow_for += frame_s;
            self.fast_for = 0.0;
        } else if fast {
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
        // A sudden increase in trace cost (e.g. falling bodies) can last
        // less than a second. Skip intermediate sizes on sustained overload.
        let emergency = self.avg_gpu.filter(|&(scaled, fixed)| scaled > self.target_s && scaled + fixed > self.target_s * 1.7);
        if (self.slow_for >= 0.5 || (self.slow_for >= 0.14 && emergency.is_some())) && at + 1 < STEPS.len() {
            if self.since_up < 3.0 {
                self.backoff = (self.backoff * 2.0).min(60.0);
            }
            self.up_held = false;
            self.changed();
            let mut next = at + 1;
            if let Some((scaled, fixed)) = emergency {
                while next + 1 < STEPS.len() && scaled * f64::from(STEPS[next] / current).powi(2) + fixed > self.target_s {
                    next += 1;
                }
            }
            return Some(STEPS[next]);
        }
        if self.fast_for >= self.backoff && at > 0 && STEPS[at - 1] <= self.max + 1e-3 {
            self.since_up = 0.0;
            self.up_held = true;
            self.changed();
            return Some(STEPS[at - 1]);
        }
        None
    }

    /// The scale changed: start the averages over at the new size.
    fn changed(&mut self) {
        self.slow_for = 0.0;
        self.fast_for = 0.0;
        self.avg_gpu = None;
        self.settle = 8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn severe_trace_load_skips_steps_but_one_spike_does_not() {
        let mut a = AutoScale::new(1.0);
        let mut step = None;
        for i in 0..4 {
            step = a.update(1.0, 0.04, 0.002, Some((0.035, 0.005)));
            if i < 3 {
                assert_eq!(step, None);
            }
        }
        assert_eq!(step, Some(0.75));
        let mut scale = step.unwrap();
        run_gpu(&mut a, &mut scale, |_| 0.040, 10.);
        assert_eq!(scale, 0.75);
        run_gpu(&mut a, &mut scale, |_| 0.006, 15.);
        assert_eq!(scale, 1.0);
    }

    fn run(a: &mut AutoScale, scale: &mut f32, frame: impl Fn(f32) -> f64, cpu: f64, secs: f64) {
        let mut t = 0.0;
        while t < secs {
            let f = frame(*scale);
            if let Some(s) = a.update(*scale, f, cpu, None) {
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
            if let Some(s) = a.update(scale, f, 0.002, None) {
                if s > scale {
                    ups += 1;
                }
                scale = s;
            }
            t += f;
        }
        assert!(ups <= 7, "{ups} tries up in two minutes");
    }

    /// Frames of a 144 Hz display with vsync on (a frame waits for the next
    /// refresh) whose GPU takes `gpu(scale)`.
    fn run_gpu(a: &mut AutoScale, scale: &mut f32, gpu: impl Fn(f32) -> f64, secs: f64) {
        let mut t = 0.0;
        // the times read back are three frames old
        let mut lag = std::collections::VecDeque::from([gpu(*scale); 3]);
        while t < secs {
            lag.push_back(gpu(*scale));
            let g = lag.pop_front().unwrap();
            let f = (g / (1.0 / 144.0)).ceil() * (1.0 / 144.0);
            if let Some(s) = a.update(*scale, f, 0.002, Some((g - 0.002, 0.002))) {
                *scale = s;
            }
            t += f;
        }
    }

    #[test]
    fn by_gpu_time_the_display_wait_does_not_count() {
        // 9 ms of GPU work shown at 60 Hz: 16.7 ms frames, no room to spare
        // by the clock, plenty by the GPU: stays at full size
        let mut a = AutoScale::new(1.0);
        let mut scale = 1.0;
        let mut t = 0.0;
        while t < 20.0 {
            if let Some(s) = a.update(scale, 1.0 / 60.0, 0.002, Some((0.007, 0.002))) {
                scale = s;
            }
            t += 1.0 / 60.0;
        }
        assert_eq!(scale, 1.0);
    }

    #[test]
    fn by_gpu_time_settles_on_the_largest_scale_that_fits() {
        // 24 ms at full size, as the 3050 Ti in the static view
        let gpu = |s: f32| 0.022 * (s * s) as f64 + 0.002;
        let mut a = AutoScale::new(1.0);
        let mut scale = 1.0;
        run_gpu(&mut a, &mut scale, gpu, 30.0);
        // 0.75: 14.4 ms fits under 15.3; 0.85: 17.9 does not
        assert_eq!(scale, 0.75);
        // straight down past the scale that fits it does not go
        let mut a = AutoScale::new(1.0);
        let mut scale = 1.0;
        let mut lowest = 1.0f32;
        let mut t = 0.0;
        while t < 10.0 {
            run_gpu(&mut a, &mut scale, gpu, 0.05);
            lowest = lowest.min(scale);
            t += 0.05;
        }
        assert_eq!(lowest, 0.75);
        // and it does not keep trying the step that cannot fit
        let mut ups = 0;
        let mut t = 0.0;
        while t < 60.0 {
            let g = gpu(scale);
            if let Some(s) = a.update(scale, 1.0 / 60.0, 0.002, Some((g - 0.002, 0.002))) {
                ups += usize::from(s > scale);
                scale = s;
            }
            t += 1.0 / 60.0;
        }
        assert_eq!(ups, 0);
        assert_eq!(scale, 0.75);
    }
}
