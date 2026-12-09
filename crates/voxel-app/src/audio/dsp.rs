//! The filters of the mix: one-pole low-passes (sounds behind rock, the
//! muffle under water) and a small reverb for caves and rooms (combs and
//! all-passes in the manner of Schroeder and Moorer).

use std::f32::consts::TAU;

/// One-pole low-pass: `y += k (x - y)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePole {
    pub y: f32,
}

/// The coefficient of a one-pole low-pass cutting off at `hz`.
pub fn lowpass_k(hz: f32, rate: f32) -> f32 {
    1.0 - (-TAU * hz.max(1.0) / rate).exp()
}

impl OnePole {
    pub fn run(&mut self, x: f32, k: f32) -> f32 {
        self.y += k * (x - self.y);
        self.y
    }
}

/// Two one-poles in a row (12 dB per octave), per channel.
#[derive(Clone, Copy, Debug, Default)]
pub struct Muffle {
    a: [OnePole; 2],
    b: [OnePole; 2],
}

impl Muffle {
    /// Filter one stereo frame at the coefficient `k` ([`lowpass_k`]); `k`
    /// of 1 or more lets it through unchanged.
    pub fn run(&mut self, x: [f32; 2], k: f32) -> [f32; 2] {
        if k >= 1.0 {
            // keep the state following, so a filter that closes later starts smoothly
            for ((a, b), v) in self.a.iter_mut().zip(&mut self.b).zip(x) {
                a.y = v;
                b.y = v;
            }
            return x;
        }
        let (a, b) = (&mut self.a, &mut self.b);
        [0, 1].map(|c| b[c].run(a[c].run(x[c], k), k))
    }
}

/// The cut-off of the muffle for a share `u` (0..1) of the head under water:
/// open at 0, about 450 Hz at 1, on a log scale between.
pub fn underwater_hz(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    20000.0 * (450.0f32 / 20000.0).powf(u)
}

/// How much slower sounds play with the head under water (at `u` = 1, 0.8).
pub fn underwater_pitch(u: f32) -> f32 {
    1.0 - 0.2 * u.clamp(0.0, 1.0)
}

/// The cut-off for a source heard through `muffle` (0..1) of solid ground.
pub fn occluded_hz(muffle: f32) -> f32 {
    let m = muffle.clamp(0.0, 1.0);
    20000.0 * (700.0f32 / 20000.0).powf(m)
}

/// A value that glides to its target over about `seconds`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Glide {
    pub value: f32,
    pub target: f32,
}

impl Glide {
    pub fn step(&mut self, seconds: f32, rate: f32) -> f32 {
        let k = 1.0 - (-1.0 / (seconds.max(1e-4) * rate)).exp();
        self.value += k * (self.target - self.value);
        self.value
    }
}

/// A feedback comb with a damping low-pass in its loop.
#[derive(Clone, Debug)]
struct Comb {
    buf: Vec<f32>,
    at: usize,
    len: usize,
    damp: f32,
}

impl Comb {
    fn new(max: usize) -> Self {
        Self { buf: vec![0.0; max.max(1)], at: 0, len: max.max(1), damp: 0.0 }
    }
    fn run(&mut self, x: f32, feedback: f32, damping: f32) -> f32 {
        let i = self.at % self.len;
        let y = self.buf[i];
        self.damp = y * (1.0 - damping) + self.damp * damping;
        self.buf[i] = x + self.damp * feedback;
        self.at = (i + 1) % self.len;
        y
    }
}

#[derive(Clone, Debug)]
struct AllPass {
    buf: Vec<f32>,
    at: usize,
}

impl AllPass {
    fn run(&mut self, x: f32) -> f32 {
        let i = self.at;
        let b = self.buf[i];
        let y = b - x;
        self.buf[i] = x + b * 0.5;
        self.at = (i + 1) % self.buf.len();
        y
    }
}

/// Comb delays at the reference room size, seconds (left; the right
/// channel's are 0.5 ms longer so the tail is wide).
const COMBS_S: [f32; 4] = [0.0297, 0.0371, 0.0411, 0.0437];
const ALLPASS_S: [f32; 2] = [0.005, 0.0017];
/// Room size factors the comb delays can take.
pub const MIN_SIZE: f32 = 0.5;
pub const MAX_SIZE: f32 = 3.0;

/// The reverb: mono in, stereo out. Its decay time and level glide to
/// their targets; the room size moves the comb delays (echoes further
/// apart in a larger room).
#[derive(Clone, Debug)]
pub struct Reverb {
    rate: f32,
    combs: [[Comb; 4]; 2],
    allpasses: [[AllPass; 2]; 2],
    /// Decay to -60 dB, seconds, and the wet level.
    pub time: Glide,
    pub mix: Glide,
    size: f32,
}

impl Reverb {
    pub fn new(rate: f32) -> Self {
        let comb = |s: f32, extra: f32| Comb::new(((s * MAX_SIZE + extra) * rate) as usize + 1);
        let ap = |s: f32| AllPass { buf: vec![0.0; ((s * rate) as usize).max(1)], at: 0 };
        let mut r = Self {
            rate,
            combs: [COMBS_S.map(|s| comb(s, 0.0)), COMBS_S.map(|s| comb(s, 0.0005))],
            allpasses: [ALLPASS_S.map(ap), ALLPASS_S.map(ap)],
            time: Glide::default(),
            mix: Glide::default(),
            size: 0.0,
        };
        r.set_size(1.0);
        r
    }

    /// Room size factor (1 is a room about 4 m across); clamped to
    /// [`MIN_SIZE`]..[`MAX_SIZE`].
    pub fn set_size(&mut self, size: f32) {
        let size = size.clamp(MIN_SIZE, MAX_SIZE);
        if (size - self.size).abs() < 0.05 {
            return;
        }
        self.size = size;
        for (ch, combs) in self.combs.iter_mut().enumerate() {
            for (c, s) in combs.iter_mut().zip(COMBS_S) {
                c.len = (((s * size) + 0.0005 * ch as f32) * self.rate).max(1.0) as usize;
                c.len = c.len.min(c.buf.len());
            }
        }
    }

    /// One frame: the reverberant part only (add it to the dry signal).
    pub fn run(&mut self, x: f32) -> [f32; 2] {
        let t = self.time.step(0.3, self.rate);
        let mix = self.mix.step(0.3, self.rate);
        if mix < 1e-4 && t < 1e-3 {
            return [0.0; 2];
        }
        let mut out = [0.0; 2];
        for (ch, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for c in &mut self.combs[ch] {
                // gain per round trip for a decay of 60 dB in `t` seconds
                let g = if t > 1e-3 { 10f32.powf(-3.0 * c.len as f32 / self.rate / t) } else { 0.0 };
                acc += c.run(x * 0.25, g.min(0.98), 0.25);
            }
            for a in &mut self.allpasses[ch] {
                acc = a.run(acc);
            }
            *o = acc * mix;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    fn sine(hz: f32, rate: f32, n: usize) -> Vec<f32> {
        (0..n).map(|i| (TAU * hz * i as f32 / rate).sin()).collect()
    }

    #[test]
    fn muffle_cuts_the_highs_and_keeps_the_lows() {
        let rate = 48000.0;
        let k = lowpass_k(underwater_hz(1.0), rate);
        let through = |hz: f32| {
            let mut m = Muffle::default();
            let out: Vec<f32> = sine(hz, rate, 9600).into_iter().map(|v| m.run([v, v], k)[0]).collect();
            rms(&out[4800..]) / rms(&sine(hz, rate, 4800))
        };
        let (low, high) = (through(100.0), through(5000.0));
        assert!(low > 0.8, "low {low}");
        assert!(high < 0.03, "high {high}");
        // open: unchanged
        let mut m = Muffle::default();
        assert_eq!(m.run([0.3, -0.2], 1.0), [0.3, -0.2]);
        assert!(underwater_hz(0.0) >= 19999.0 && underwater_hz(0.5) < underwater_hz(0.2));
        assert!(occluded_hz(1.0) < 1000.0 && underwater_pitch(1.0) < 0.85);
    }

    /// Going under water closes the filter over a fraction of a second,
    /// without a jump.
    #[test]
    fn the_surface_crossfades() {
        let rate = 48000.0;
        let x = sine(3000.0, rate, 24000);
        let mut m = Muffle::default();
        let mut u = Glide { target: 1.0, ..Glide::default() };
        let out: Vec<f32> = x.iter().map(|v| m.run([*v, *v], lowpass_k(underwater_hz(u.step(0.12, rate)), rate))[0]).collect();
        let level: Vec<f32> = out.chunks(480).map(rms).collect();
        assert!(level[0] > 0.6 && *level.last().unwrap() < 0.05, "{:?}", &level[..4]);
        for w in level.windows(2) {
            assert!(w[1] <= w[0] * 1.05 + 1e-3, "rises: {w:?}");
            assert!(w[1] > w[0] * 0.6, "falls too fast: {w:?}");
        }
    }

    /// The reverb's tail lasts about the time asked for, and a dry room
    /// has none.
    #[test]
    fn reverb_decays_in_its_time() {
        let rate = 48000.0;
        for t60 in [0.6f32, 1.8] {
            let mut r = Reverb::new(rate);
            r.time = Glide { value: t60, target: t60 };
            r.mix = Glide { value: 1.0, target: 1.0 };
            let mut out = vec![];
            for i in 0..(rate as usize * 3) {
                out.push(r.run(if i < 48 { 1.0 } else { 0.0 })[0]);
            }
            let w = 2400;
            let env: Vec<f32> = out.chunks(w).map(rms).collect();
            let peak = env.iter().cloned().fold(0.0, f32::max);
            // time until the level is 30 dB down, doubled
            let k = env.iter().rposition(|&v| v > peak * 10f32.powf(-1.5)).unwrap();
            let measured = 2.0 * (k as f32 + 1.0) * w as f32 / rate;
            assert!(measured > 0.6 * t60 && measured < 1.6 * t60, "asked {t60} s, measured {measured} s");
            assert!(out.iter().all(|v| v.is_finite()));
        }
        let mut dry = Reverb::new(rate);
        assert!((0..4800).all(|i| dry.run(if i == 0 { 1.0 } else { 0.0 }) == [0.0; 2]));
        let mut big = Reverb::new(rate);
        big.set_size(9.0);
        assert_eq!(big.size, MAX_SIZE);
    }
}
