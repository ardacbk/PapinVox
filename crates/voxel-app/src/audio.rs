//! Sound effects, synthesised: no sound files. The engine only queues
//! [`SoundEvent`]s ([`crate::Engine::play`]); the window layer places them
//! around the listener (distance and left/right) and mixes them on the
//! audio thread. The recipes are filtered noise and short sine sweeps, each
//! voice with its own random pitch so repeated steps do not sound the same.

#[cfg(feature = "audio")]
use std::sync::mpsc::{channel, Receiver, Sender};

#[cfg(feature = "audio")]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use glam::Vec3;
use voxel_render::Camera;

/// The built-in sounds. Games can play them too, or a plain tone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sound {
    /// Material broken off: a short crunch.
    Dig,
    /// Material set down: a thump with a click.
    Place,
    /// A footstep. `hardness` 0 is grass and earth, 0.5 wood, 1 stone.
    Step { hardness: f32 },
    /// Feet hitting the ground after a fall; `strength` 0..1.
    Land { strength: f32 },
    /// Pushing off the ground.
    Jump,
    /// A loose piece hitting the ground or another piece; `strength` 0..1,
    /// `weight` 0 (a pebble) to 1 (a trunk) lowers the pitch.
    Impact { strength: f32, weight: f32 },
    /// Something hitting water; `strength` 0..1.
    Splash { strength: f32 },
    /// A piece leaving the hand.
    Throw,
    /// A piece picked up or put down.
    Pick,
    /// A sine tone for user interfaces, with a soft start and end.
    Tone { hz: f32, seconds: f32 },
}

/// A sound to play: where (global cells; `None` is at the listener, for
/// interface sounds) and how loud (1 is full volume at the listener).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundEvent {
    pub sound: Sound,
    pub at: Option<Vec3>,
    pub volume: f32,
}

/// Voices mixed at once; the oldest ones give way to new ones.
#[cfg(feature = "audio")]
const MAX_VOICES: usize = 48;
/// Distance at which a sound is half as loud, metres.
const HALF_M: f32 = 6.0;

/// One sound being played: its recipe and filter state.
struct Voice {
    sound: Sound,
    /// Samples played so far, and in all.
    n: u32,
    len: u32,
    gain: [f32; 2],
    /// Random pitch factor around 1.
    pitch: f32,
    rng: u32,
    lp: f32,
    lp2: f32,
    phase: f32,
}

impl Voice {
    fn new(sound: Sound, gain: [f32; 2], seed: u32, rate: f32) -> Self {
        let mut rng = seed.wrapping_mul(0x9E37_79B9) | 1;
        let pitch = 0.88 + 0.24 * next(&mut rng);
        let seconds = match sound {
            Sound::Dig => 0.16,
            Sound::Place => 0.14,
            Sound::Step { .. } => 0.09,
            Sound::Land { .. } => 0.22,
            Sound::Jump => 0.07,
            Sound::Impact { weight, .. } => 0.12 + 0.2 * weight.clamp(0.0, 1.0),
            Sound::Splash { strength } => 0.25 + 0.45 * strength.clamp(0.0, 1.0),
            Sound::Throw => 0.28,
            Sound::Pick => 0.08,
            Sound::Tone { seconds, .. } => seconds.max(0.01),
        };
        Self { sound, n: 0, len: (seconds * rate) as u32, gain, pitch, rng, lp: 0.0, lp2: 0.0, phase: 0.0 }
    }

    /// The next sample, mono.
    fn sample(&mut self, rate: f32) -> f32 {
        let t = self.n as f32 / rate;
        let u = self.n as f32 / self.len as f32;
        self.n += 1;
        let noise = next(&mut self.rng) * 2.0 - 1.0;
        let tau = std::f32::consts::TAU;
        // one-pole low-pass coefficient for a cut-off in Hz
        let lp = |hz: f32| 1.0 - (-tau * hz / rate).exp();
        let p = self.pitch;
        match self.sound {
            Sound::Dig => {
                // crumbly noise: grains of random loudness
                self.lp += lp(1800.0 * p) * (noise - self.lp);
                let grain = if self.n.is_multiple_of(300) { next(&mut self.rng) } else { 1.0 };
                self.lp2 = self.lp2 * 0.9 + grain * 0.1;
                self.lp * (-t / 0.05).exp() * (0.6 + 0.8 * self.lp2) * 1.6
            }
            Sound::Place => {
                let hz = 150.0 * p * (1.0 - 0.45 * u);
                self.phase += tau * hz / rate;
                self.lp += lp(3000.0) * (noise - self.lp);
                self.phase.sin() * (-t / 0.05).exp() * 0.9 + self.lp * (-t / 0.008).exp() * 0.8
            }
            Sound::Step { hardness } => {
                let h = hardness.clamp(0.0, 1.0);
                // soft steps are dull, hard ones bright and short
                self.lp += lp((500.0 + 3500.0 * h) * p) * (noise - self.lp);
                let body = if h > 0.3 {
                    self.phase += tau * (180.0 + 500.0 * h) * p / rate;
                    self.phase.sin() * (-t / 0.02).exp() * 0.4 * h
                } else {
                    0.0
                };
                let decay = 0.045 - 0.025 * h;
                (self.lp * (1.0 + h) * (-t / decay).exp() + body) * (t / 0.004).min(1.0)
            }
            Sound::Land { strength } => {
                let hz = 95.0 * p * (1.0 - 0.5 * u);
                self.phase += tau * hz / rate;
                self.lp += lp(700.0) * (noise - self.lp);
                let s = 0.4 + 0.6 * strength.clamp(0.0, 1.0);
                (self.phase.sin() * 1.1 + self.lp * 1.5) * (-t / 0.07).exp() * s
            }
            Sound::Impact { strength, weight } => {
                let w = weight.clamp(0.0, 1.0);
                let hz = (200.0 - 140.0 * w) * p * (1.0 - 0.4 * u);
                self.phase += tau * hz / rate;
                self.lp += lp((2500.0 - 1800.0 * w) * p) * (noise - self.lp);
                let len_s = self.len as f32 / rate;
                let body = self.phase.sin() * (-t / (0.35 * len_s)).exp();
                let crack = self.lp * (-t / 0.015).exp() * 1.4;
                (body + crack) * (0.4 + 0.6 * strength.clamp(0.0, 1.0))
            }
            Sound::Jump => {
                self.lp += lp(900.0 * p) * (noise - self.lp);
                self.lp * (t / 0.01).min(1.0) * (-t / 0.03).exp() * 1.2
            }
            Sound::Splash { strength } => {
                // band of noise (low-pass minus a lower low-pass), with a
                // falling bubble tone
                self.lp += lp(2600.0 * p) * (noise - self.lp);
                self.lp2 += lp(250.0) * (self.lp - self.lp2);
                let len_s = self.len as f32 / rate;
                let env = (t / 0.006).min(1.0) * (-t / (0.3 * len_s)).exp();
                let hz = (500.0 + 300.0 * next(&mut self.rng)) * p * (1.0 - 0.4 * u);
                self.phase += tau * hz / rate;
                let bubble = self.phase.sin() * 0.15 * (1.0 - u);
                ((self.lp - self.lp2) * 1.8 + bubble) * env * (0.5 + 0.5 * strength.clamp(0.0, 1.0))
            }
            Sound::Throw => {
                // a whoosh: noise through a filter that opens and closes
                let open = (std::f32::consts::PI * u).sin();
                self.lp += lp((300.0 + 2200.0 * open) * p) * (noise - self.lp);
                self.lp * open * open * 1.4
            }
            Sound::Pick => {
                let hz = (520.0 + 500.0 * u) * p;
                self.phase += tau * hz / rate;
                self.phase.sin() * (1.0 - u) * (t / 0.003).min(1.0) * 0.5
            }
            Sound::Tone { hz, seconds } => {
                self.phase += tau * hz / rate;
                let fade = (t / 0.01).min(1.0) * ((seconds - t) / 0.03).clamp(0.0, 1.0);
                self.phase.sin() * fade * 0.4
            }
        }
    }
}

/// Uniform 0..1 from a xorshift state.
fn next(s: &mut u32) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    (*s >> 8) as f32 / (1u32 << 24) as f32
}

/// Mix the voices into an interleaved buffer of `channels` channels.
fn mix(voices: &mut Vec<Voice>, out: &mut [f32], channels: usize, rate: f32) {
    out.fill(0.0);
    for v in voices.iter_mut() {
        for frame in out.chunks_mut(channels) {
            if v.n >= v.len {
                break;
            }
            let s = v.sample(rate);
            if channels == 1 {
                frame[0] += s * 0.5 * (v.gain[0] + v.gain[1]);
            } else {
                frame[0] += s * v.gain[0];
                frame[1] += s * v.gain[1];
            }
        }
    }
    voices.retain(|v| v.n < v.len);
    // soft limit, so many loud sounds at once do not clip harshly
    for s in out.iter_mut() {
        *s = s.tanh();
    }
}

/// Gains for the left and right ear of a sound at `at`, heard from `camera`.
/// `None` when it is too quiet to play.
pub fn place(ev: &SoundEvent, camera: &Camera, cells_per_metre: f32, master: f32) -> Option<[f32; 2]> {
    let (mut gain, mut pan) = (ev.volume * master, 0.0);
    if let Some(at) = ev.at {
        let d = at - camera.pos;
        let m = d.length() / cells_per_metre;
        gain /= 1.0 + m / HALF_M;
        if m > 0.01 {
            let (_, right, _) = camera.basis();
            pan = (d.normalize().dot(right) * 0.8).clamp(-1.0, 1.0);
        }
    }
    (gain > 0.003).then(|| {
        // equal power
        let a = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
        [gain * a.cos(), gain * a.sin()]
    })
}

/// The output stream. Dropping it stops the sound.
#[cfg(feature = "audio")]
pub struct Audio {
    _stream: cpal::Stream,
    send: Sender<(Sound, [f32; 2])>,
    rate: f32,
}

#[cfg(feature = "audio")]
impl Audio {
    /// Open the default output device; `None` (with a note on stderr) when
    /// there is none or it refuses, and the game runs silent.
    pub fn open() -> Option<Self> {
        match Self::try_open() {
            Ok(a) => Some(a),
            Err(e) => {
                eprintln!("no sound: {e}");
                None
            }
        }
    }

    fn try_open() -> Result<Self, String> {
        let device = cpal::default_host().default_output_device().ok_or("no output device")?;
        let supported = device.default_output_config().map_err(|e| e.to_string())?;
        let format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        let rate = config.sample_rate as f32;
        let channels = config.channels as usize;
        let (send, recv) = channel();
        let stream = match format {
            cpal::SampleFormat::F32 => Self::stream::<f32>(&device, &config, recv, channels, rate),
            cpal::SampleFormat::I16 => Self::stream::<i16>(&device, &config, recv, channels, rate),
            cpal::SampleFormat::U16 => Self::stream::<u16>(&device, &config, recv, channels, rate),
            cpal::SampleFormat::I32 => Self::stream::<i32>(&device, &config, recv, channels, rate),
            f => return Err(format!("unsupported sample format {f}")),
        }?;
        stream.play().map_err(|e| e.to_string())?;
        Ok(Self { _stream: stream, send, rate })
    }

    fn stream<T: cpal::SizedSample + cpal::FromSample<f32>>(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        recv: Receiver<(Sound, [f32; 2])>,
        channels: usize,
        rate: f32,
    ) -> Result<cpal::Stream, String> {
        let mut voices: Vec<Voice> = Vec::with_capacity(MAX_VOICES);
        let mut buf: Vec<f32> = Vec::new();
        let mut seed = 1u32;
        device
            .build_output_stream(
                *config,
                move |data: &mut [T], _| {
                    while let Ok((sound, gain)) = recv.try_recv() {
                        if voices.len() >= MAX_VOICES {
                            voices.remove(0);
                        }
                        seed = seed.wrapping_add(1);
                        voices.push(Voice::new(sound, gain, seed, rate));
                    }
                    buf.resize(data.len(), 0.0);
                    mix(&mut voices, &mut buf, channels, rate);
                    for (d, s) in data.iter_mut().zip(&buf) {
                        *d = T::from_sample(*s);
                    }
                },
                |e| eprintln!("sound: {e}"),
                None,
            )
            .map_err(|e| e.to_string())
    }

    /// Play `events` as heard from `camera`.
    pub fn play(&self, events: impl IntoIterator<Item = SoundEvent>, camera: &Camera, cells_per_metre: f32, master: f32) {
        for ev in events {
            if let Some(gain) = place(&ev, camera, cells_per_metre, master) {
                let _ = self.send.send((ev.sound, gain));
            }
        }
    }

    /// Output sample rate, Hz.
    pub fn rate(&self) -> f32 {
        self.rate
    }
}

/// Without the `audio` feature there is no output: [`Audio::open`] gives
/// `None` and the game runs silent.
#[cfg(not(feature = "audio"))]
pub struct Audio;

#[cfg(not(feature = "audio"))]
impl Audio {
    pub fn open() -> Option<Self> {
        None
    }
    pub fn play(&self, events: impl IntoIterator<Item = SoundEvent>, camera: &Camera, cells_per_metre: f32, master: f32) {
        let _ = (events.into_iter(), camera, cells_per_metre, master);
    }
    pub fn rate(&self) -> f32 {
        48000.0
    }
}

/// Render `sound` alone into mono samples at `rate` (for tests and tools).
pub fn render(sound: Sound, rate: f32) -> Vec<f32> {
    let mut v = vec![Voice::new(sound, [1.0, 1.0], 7, rate)];
    let len = v[0].len as usize;
    let mut out = vec![0.0; len * 2];
    mix(&mut v, &mut out, 2, rate);
    out.chunks(2).map(|f| f[0]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sound_is_audible_finite_and_ends() {
        let all = [
            Sound::Dig,
            Sound::Place,
            Sound::Step { hardness: 0.0 },
            Sound::Step { hardness: 1.0 },
            Sound::Land { strength: 1.0 },
            Sound::Jump,
            Sound::Impact { strength: 1.0, weight: 0.0 },
            Sound::Impact { strength: 0.3, weight: 1.0 },
            Sound::Splash { strength: 1.0 },
            Sound::Throw,
            Sound::Pick,
            Sound::Tone { hz: 440.0, seconds: 0.2 },
        ];
        for s in all {
            let x = render(s, 48000.0);
            assert!(!x.is_empty() && x.len() < 48000, "{s:?}: {} samples", x.len());
            assert!(x.iter().all(|v| v.is_finite() && v.abs() <= 1.0), "{s:?}");
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(peak > 0.05, "{s:?}: peak {peak}");
            // fades out: the last 5 % is quiet
            let tail = &x[x.len() * 95 / 100..];
            assert!(tail.iter().all(|v| v.abs() < 0.6 * peak + 0.02), "{s:?}");
        }
    }

    #[test]
    fn far_and_side_sounds() {
        let cam = Camera::look_at(Vec3::ZERO, Vec3::X, 70.0);
        let at = |p: Vec3| SoundEvent { sound: Sound::Dig, at: Some(p), volume: 1.0 };
        let near = place(&at(Vec3::new(10.0, 0.0, 0.0)), &cam, 10.0, 1.0).unwrap();
        let far = place(&at(Vec3::new(400.0, 0.0, 0.0)), &cam, 10.0, 1.0).unwrap();
        assert!(far[0] + far[1] < 0.5 * (near[0] + near[1]));
        // to the camera's right: louder in the right ear
        let (_, right, _) = cam.basis();
        let side = place(&at(right * 20.0), &cam, 10.0, 1.0).unwrap();
        assert!(side[1] > 2.0 * side[0], "{side:?}");
        // muted
        assert!(place(&at(Vec3::X), &cam, 10.0, 0.0).is_none());
    }
}
