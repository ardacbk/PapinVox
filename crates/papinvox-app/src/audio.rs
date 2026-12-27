//! Sound. The built-in effects are synthesised (filtered noise and short
//! sine sweeps, each voice with its own random pitch so repeated steps do
//! not sound the same); games add WAV and Ogg Vorbis files
//! ([`crate::Engine::play_file`]) and a music track that fades in and out
//! ([`crate::Engine::play_music`]). The engine only queues [`SoundEvent`]s
//! ([`crate::Engine::play`]); the window layer places them around the
//! listener (distance and left/right) and mixes them on the audio thread.
//! Besides these, three beds play all the time at levels the engine sets
//! ([`Ambience`]): still water lapping, flowing water babbling,
//! rain, and fire crackling.
//!
//! The world shapes what is heard ([`Acoustics`]): with the head under
//! water everything is muffled and lower, crossfading at the surface; in a
//! cave or a closed room the sound rings on (a reverb sized from rays cast
//! round the listener); a source behind rock or earth is muffled
//! ([`SoundEvent::muffle`]). The music stays clear of all three.

use std::collections::VecDeque;
use std::sync::mpsc::{sync_channel, Receiver, TryRecvError};
use std::sync::Arc;

#[cfg(feature = "audio")]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use glam::Vec3;
use papinvox_render::Camera;

pub mod decode;
pub mod dsp;
mod env;

pub use decode::Clip;
use dsp::{lowpass_k, Glide, Muffle, Reverb};
pub use env::{measure, occlusion, Acoustics, ClipId, MusicCmd, SoundState};

/// The built-in sounds. Games can play them too, or a plain tone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sound {
    /// Material broken off: a short crunch.
    Dig,
    /// A sharp bite followed by the hollow ring of a trunk.
    Chop,
    /// Low sliding rumble and a scattering of grains.
    Earth,
    /// Soft friction under pressure, with a wet release as clay peels away.
    Clay { cut: bool },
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
    /// Something hitting water; `strength` 0..1: the plop of the cavity it
    /// makes, spray, bubbles and, for a hard hit, drops falling back.
    Splash { strength: f32 },
    /// A swimming stroke: water pushed aside, a few bubbles.
    Swim,
    /// A piece leaving the hand.
    Throw,
    /// A piece picked up or put down.
    Pick,
    /// A blast; `strength` 0..1: a crack, a deep boom and a rumble that
    /// rolls on for up to a second.
    Blast { strength: f32 },
    /// Thunder; `far` 0 (a crack right here) to 1 (a long roll from beyond
    /// the hills).
    Thunder { far: f32 },
    /// Timber or masonry under too much load: a groan with small cracks.
    Strain { wood: bool },
    /// A sine tone for user interfaces, with a soft start and end.
    Tone { hz: f32, seconds: f32 },
    /// A sound file loaded with [`crate::Engine::load_sound`], played at
    /// `speed` (1 is as recorded).
    Clip { clip: ClipId, speed: f32 },
}

/// A sound to play: where (global cells; `None` is at the listener, for
/// interface sounds) and how loud (1 is full volume at the listener).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundEvent {
    pub sound: Sound,
    pub at: Option<Vec3>,
    pub volume: f32,
    /// How much solid ground lies between it and the listener, 0..1: the
    /// highs are cut and it is a little quieter. Measured by
    /// [`crate::Engine::take_sounds`]; a game may set it for its own reasons.
    pub muffle: f32,
}

impl SoundEvent {
    /// A sound at `at` (`None`: at the listener) at `volume`, not muffled.
    pub fn new(sound: Sound, at: Option<Vec3>, volume: f32) -> Self {
        Self { sound, at, volume, muffle: 0.0 }
    }
}

/// Voices mixed at once; the oldest ones give way to new ones.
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
    /// Random pitch factor around 1, times the slowing under water.
    pitch: f32,
    base_pitch: f32,
    /// The occlusion filter: its coefficient (1 is open) and state.
    muffle_k: f32,
    filt: Muffle,
    rng: u32,
    lp: f32,
    lp2: f32,
    phase: f32,
    bubbles: Bubbles,
    /// A drop falling back: its loudness, decaying.
    drop: f32,
}

/// Small air bubbles in water, one at a time: each a short sine that rises
/// in pitch as it closes ("plink"). [`Bubbles::sample`] starts new ones at
/// random at a given rate.
#[derive(Clone, Copy, Default)]
struct Bubbles {
    t: f32,
    len: f32,
    hz: f32,
    amp: f32,
    phase: f32,
}

impl Bubbles {
    /// One sample; `per_s`: new bubbles a second, `hz`: their pitch range.
    fn sample(&mut self, rng: &mut u32, rate: f32, per_s: f32, hz: (f32, f32), amp: f32) -> f32 {
        if self.t >= self.len {
            if next(rng) < per_s / rate {
                self.t = 0.0;
                self.len = 0.012 + 0.03 * next(rng);
                self.hz = hz.0 + (hz.1 - hz.0) * next(rng);
                self.amp = amp * (0.4 + 0.6 * next(rng));
            } else {
                return 0.0;
            }
        }
        let u = self.t / self.len;
        self.t += 1.0 / rate;
        self.phase += std::f32::consts::TAU * self.hz * (1.0 + 0.6 * u) / rate;
        self.phase.sin() * self.amp * (1.0 - u) * (self.t / 0.002).min(1.0)
    }
}

/// Wood snapping in a fire: short bursts of bright noise, many faint ones
/// and now and then a loud pop, thicker some moments than others.
#[derive(Clone, Copy, Default)]
struct Crackle {
    level: f32,
    /// How fast the snap dies away, seconds.
    fade: f32,
    lp: f32,
    /// How lively the fire is just now, and what that drifts towards.
    fit: f32,
    to: f32,
}

impl Crackle {
    fn sample(&mut self, rng: &mut u32, rate: f32) -> f32 {
        if next(rng) < 2.0 / rate {
            self.to = next(rng).powi(2);
        }
        self.fit += (self.to - self.fit) * 4.0 / rate;
        if next(rng) < (3.0 + 26.0 * self.fit) / rate {
            let hard = next(rng).powi(5);
            self.level = self.level.max(0.10 + 0.75 * hard);
            self.fade = 0.0012 + 0.006 * hard;
        }
        self.level *= (-1.0 / (self.fade.max(1e-4) * rate)).exp();
        let white = next(rng) * 2.0 - 1.0;
        self.lp += 0.45 * (white - self.lp);
        (0.35 * white + self.lp) * self.level
    }
}

impl Voice {
    fn new(sound: Sound, gain: [f32; 2], seed: u32, rate: f32) -> Self {
        let mut rng = seed.wrapping_mul(0x9E37_79B9) | 1;
        let pitch = 0.88 + 0.24 * next(&mut rng);
        let seconds = match sound {
            Sound::Dig => 0.16,
            Sound::Chop => 0.32,
            Sound::Earth => 0.41,
            Sound::Clay { .. } => 0.175,
            Sound::Place => 0.14,
            Sound::Step { .. } => 0.09,
            Sound::Land { .. } => 0.22,
            Sound::Jump => 0.07,
            Sound::Impact { weight, .. } => 0.12 + 0.2 * weight.clamp(0.0, 1.0),
            Sound::Splash { strength } => 0.3 + 0.6 * strength.clamp(0.0, 1.0),
            Sound::Swim => 0.45,
            Sound::Throw => 0.28,
            Sound::Pick => 0.08,
            Sound::Blast { strength } => 0.5 + 0.45 * strength.clamp(0.0, 1.0),
            Sound::Thunder { far } => 3.2 + 3.4 * far.clamp(0.0, 1.0),
            Sound::Strain { wood } => {
                if wood {
                    0.75
                } else {
                    0.5
                }
            }
            Sound::Tone { seconds, .. } => seconds.max(0.01),
            // played by a clip voice instead
            Sound::Clip { .. } => 0.0,
        };
        Self {
            sound,
            n: 0,
            len: (seconds * rate) as u32,
            gain,
            pitch,
            base_pitch: pitch,
            muffle_k: 1.0,
            filt: Muffle::default(),
            rng,
            lp: 0.0,
            lp2: 0.0,
            phase: 0.0,
            bubbles: Bubbles::default(),
            drop: 0.0,
        }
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
            Sound::Chop => {
                self.lp += lp(4500.0 * p) * (noise - self.lp);
                let strike = (noise - self.lp) * (-t * 140.0).exp();
                let pitch = tau * (172.0 + 48.0 * (-t * 85.0).exp()) * p;
                self.phase += pitch / rate;
                let knock = (self.phase.sin() + 0.52 * (self.phase * 2.67).sin()) * (-t * 24.0).exp();
                let crack = self.lp * (0.4 + 0.6 * (self.phase * 0.74).sin().abs()) * (-t * 23.0).exp();
                0.75 * strike + 0.53 * knock + 0.62 * crack
            }
            Sound::Clay { cut } => {
                // A soft pressure envelope overlaps the next stroke. Sweep
                // the resonance up as clay peels away and down as it packs.
                let ease = (std::f32::consts::PI * u).sin();
                let slide = if cut { u } else { 1. - u };
                let pressure = 0.59 + 0.41 * (tau * t * (12. + 9. * p) * p + 70. * p).sin();
                let hz = (125. + 510. * slide * slide + 142. * pressure) * p;
                let k = (tau * hz / rate).min(0.48);
                self.lp += k * (noise * 0.66 - self.lp2 - 0.39 * self.lp);
                self.lp2 += k * self.lp;
                let rub = self.lp2 * pressure;
                let slip = self.bubbles.sample(&mut self.rng, rate, 65., (128. * p, 335. * p), 0.40);
                self.drop += lp(190.) * (noise - self.drop);
                (rub + slip + self.drop * 0.14) * ease * ease
            }
            Sound::Earth => {
                self.lp += lp(130.0 * p) * (noise - self.lp);
                self.lp2 += lp((1200.0 - 860.0 * u) * p) * (noise - self.lp2);
                let envelope = (1.0 - (-t * 62.0).exp()) * (1.0 - u).powi(2);
                let gravel = (self.lp2 - self.lp) * (1.0 + (t * 94.0).sin() * 0.46);
                (self.lp * 5.0 + gravel * 0.83) * envelope
            }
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
            Sound::Blast { strength } => {
                let s = strength.clamp(0.0, 1.0);
                // a falling low thump under low-passed noise: the crack
                // dies in tens of ms, the rumble rolls on
                let hz = (70.0 - 25.0 * s) * p * (1.0 - 0.5 * u);
                self.phase += tau * hz / rate;
                self.lp += lp(2600.0 * p) * (noise - self.lp);
                self.lp2 += lp(220.0) * (noise - self.lp2);
                let len_s = self.len as f32 / rate;
                let boom = self.phase.sin() * (-t / (0.12 + 0.1 * s)).exp() * 1.1;
                let crack = self.lp * (-t / 0.02).exp() * 1.3;
                let rumble = self.lp2 * 3.0 * (-t / (0.3 * len_s)).exp() * (1.0 - u);
                ((boom + crack + rumble) * (0.5 + 0.5 * s) * (t / 0.001).min(1.0)).clamp(-1.0, 1.0)
            }
            Sound::Thunder { far } => {
                let f = far.clamp(0.0, 1.0);
                // each kink of the channel is heard in its own time: claps
                // that run into one another, duller from further away
                if next(&mut self.rng) < (9.0 - 4.0 * f) * (1.0 - u) / rate {
                    self.drop = self.drop.max(0.35 + 0.65 * next(&mut self.rng));
                }
                self.drop *= (-1.0 / ((0.10 + 0.16 * f) * rate)).exp();
                self.lp += lp(2400.0 - 1900.0 * f) * (noise - self.lp);
                self.lp2 += lp(150.0 - 55.0 * f) * (noise - self.lp2);
                self.phase += tau * (46.0 + 9.0 * (t * 2.3).sin()) / rate;
                let crack = noise * (-t / 0.018).exp() * (1.0 - f).powi(2) * 0.9;
                let clap = self.lp * (0.08 + self.drop) * (1.1 - 0.5 * f);
                let roll = (self.lp2 * 4.2 + 0.25 * self.phase.sin()) * (0.25 + 0.75 * self.drop);
                ((crack + clap + roll) * (1.0 - u).powf(1.3) * (t / (0.001 + 0.25 * f)).min(1.0)).clamp(-1.0, 1.0)
            }
            Sound::Strain { wood } => {
                // stick and slip: a string of small ticks that quicken and
                // slow, ringing in the piece
                let pace = if wood { 38.0 + 30.0 * (t * 9.0).sin() } else { 90.0 };
                if next(&mut self.rng) < pace / rate {
                    self.drop = 0.3 + 0.7 * next(&mut self.rng).powi(2);
                }
                self.drop *= (-1.0 / (if wood { 0.006 } else { 0.0025 } * rate)).exp();
                self.lp += lp(if wood { 1500.0 } else { 3200.0 } * p) * (noise * self.drop - self.lp);
                self.phase += tau * p * if wood { 210.0 + 60.0 * u } else { 95.0 } / rate;
                let body = self.phase.sin() * self.drop * if wood { 0.35 } else { 0.2 };
                (self.lp * 1.7 + body) * (t / 0.03).min(1.0) * (1.0 - u)
            }
            Sound::Jump => {
                self.lp += lp(900.0 * p) * (noise - self.lp);
                self.lp * (t / 0.01).min(1.0) * (-t / 0.03).exp() * 1.2
            }
            Sound::Splash { strength } => {
                let s = strength.clamp(0.0, 1.0);
                // the plop: the cavity's ring, rising as it closes (lower
                // for a bigger hit)
                let f0 = (900.0 - 350.0 * s) * p;
                self.phase += tau * f0 * (1.0 + 1.2 * (t / 0.05).min(1.0)) / rate;
                let plop = self.phase.sin() * (-t / (0.025 + 0.02 * s)).exp() * (t / 0.002).min(1.0) * 0.55;
                // spray: a band of noise, longer for a harder hit
                self.lp += lp(7000.0 * p) * (noise - self.lp);
                self.lp2 += lp(1200.0) * (self.lp - self.lp2);
                let spray = (self.lp - self.lp2) * 1.6 * (t / 0.004).min(1.0) * (-t / (0.06 + 0.22 * s)).exp() * (0.5 + 0.7 * s);
                // bubbles rising after it, thinning out
                let rate_b = (8.0 + 60.0 * s) * (1.0 - u) * (1.0 - u);
                let bub = self.bubbles.sample(&mut self.rng, rate, rate_b, (1400.0 - 300.0 * s, 4200.0 - 800.0 * s), 0.3);
                // drops falling back onto the water
                if t > 0.12 && next(&mut self.rng) < 40.0 * s * (1.0 - u) / rate {
                    self.drop = 0.3 + 0.5 * next(&mut self.rng);
                }
                self.drop *= (-1.0 / (0.004 * rate)).exp();
                let drops = noise * self.drop * 0.5;
                plop + spray + bub + drops
            }
            Sound::Swim => {
                // water pushed aside: a low swirl that swells and fades
                let open = (std::f32::consts::PI * u).sin();
                self.lp += lp((900.0 + 2600.0 * open) * p) * (noise - self.lp);
                self.lp2 += lp(450.0) * (self.lp - self.lp2);
                let bub = self.bubbles.sample(&mut self.rng, rate, 14.0 * open, (1200.0, 3000.0), 0.18);
                (self.lp - self.lp2) * open * 0.9 + bub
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
                // exact (no random pitch), only slowed under water
                self.phase += tau * hz * (self.pitch / self.base_pitch) / rate;
                let fade = (t / 0.01).min(1.0) * ((seconds - t) / 0.03).clamp(0.0, 1.0);
                self.phase.sin() * fade * 0.4
            }
            Sound::Clip { .. } => 0.0,
        }
    }
}

/// A sound file playing: where in it (frames, fractional) and how fast.
struct ClipVoice {
    clip: Arc<Clip>,
    pos: f64,
    /// Frames of the clip per output frame, before the slowing under water.
    step: f64,
    gain: [f32; 2],
    muffle_k: f32,
    filt: Muffle,
}

impl ClipVoice {
    fn done(&self) -> bool {
        self.pos >= self.clip.frames() as f64
    }

    /// The next frame, left and right; `pitch` slows it down.
    fn sample(&mut self, pitch: f32) -> [f32; 2] {
        let i = self.pos as usize;
        let f = (self.pos - i as f64) as f32;
        let (a, b) = (self.clip.frame(i), self.clip.frame(i + 1));
        self.pos += self.step * f64::from(pitch);
        let s = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
        let s = self.filt.run(s, self.muffle_k);
        [s[0] * self.gain[0], s[1] * self.gain[1]]
    }
}

/// A music track: blocks decoded on their own thread, resampled to the
/// output rate, faded in and out.
struct Track {
    rx: Receiver<Vec<f32>>,
    channels: usize,
    /// Source frames per output frame.
    step: f64,
    buf: VecDeque<f32>,
    pos: f64,
    level: f32,
    target: f32,
    /// Level change per output frame while fading.
    fade: f32,
    /// The decoder has finished (the end of a track not looped).
    ended: bool,
}

impl Track {
    fn frames(&self) -> usize {
        self.buf.len() / self.channels
    }

    fn fade_to(&mut self, target: f32, seconds: f32, rate: f32) {
        self.target = target;
        self.fade = if seconds <= 0.0 { 1.0 } else { 1.0 / (seconds * rate) };
    }

    /// Done: faded out, or played to the end.
    fn finished(&self) -> bool {
        (self.target == 0.0 && self.level <= 0.0) || (self.ended && self.frames() < 2)
    }

    fn sample(&mut self) -> [f32; 2] {
        // the next block, if decoded; an empty buffer stays silent until it is
        while !self.ended && self.pos as usize + 1 >= self.frames() {
            match self.rx.try_recv() {
                Ok(block) => self.buf.extend(block),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => self.ended = true,
            }
        }
        if self.pos as usize + 1 >= self.frames() {
            return [0.0; 2];
        }
        let c = self.channels;
        let i = self.pos as usize;
        let f = (self.pos - i as f64) as f32;
        let at = |frame: usize, ch: usize| self.buf[frame * c + ch.min(c - 1)];
        let s = [at(i, 0) + (at(i + 1, 0) - at(i, 0)) * f, at(i, 1) + (at(i + 1, 1) - at(i, 1)) * f];
        self.pos += self.step;
        // drop what was played
        let used = self.pos as usize;
        if used >= 4096 {
            self.buf.drain(..used * c);
            self.pos -= used as f64;
        }
        if self.level != self.target {
            self.level = if self.level < self.target { (self.level + self.fade).min(self.target) } else { (self.level - self.fade).max(self.target) };
        }
        [s[0] * self.level, s[1] * self.level]
    }
}

/// From the game to the audio thread.
// (without the `audio` feature only the tests send them)
#[cfg_attr(not(feature = "audio"), allow(dead_code))]
enum Msg {
    Play(Sound, [f32; 2], f32),
    Beds(BedGains),
    Clip(ClipId, Arc<Clip>),
    Env(Acoustics),
    Music { rx: Receiver<Vec<f32>>, rate: u32, channels: u16, fade_s: f32 },
    StopMusic { fade_s: f32 },
    MusicVolume(f32),
}

/// Everything the audio thread mixes.
struct Mixer {
    rate: f32,
    voices: Vec<Voice>,
    clips: Vec<ClipVoice>,
    bank: Vec<Option<Arc<Clip>>>,
    beds: Beds,
    tracks: Vec<Track>,
    music_gain: Glide,
    under: Glide,
    under_filter: Muffle,
    reverb: Reverb,
    seed: u32,
}

impl Mixer {
    fn new(rate: f32) -> Self {
        Self {
            rate,
            voices: Vec::with_capacity(MAX_VOICES),
            clips: vec![],
            bank: vec![],
            beds: Beds::new(),
            tracks: vec![],
            music_gain: Glide::default(),
            under: Glide::default(),
            under_filter: Muffle::default(),
            reverb: Reverb::new(rate),
            seed: 1,
        }
    }

    #[cfg_attr(not(feature = "audio"), allow(dead_code))]
    fn handle(&mut self, msg: Msg) {
        let rate = self.rate;
        match msg {
            Msg::Play(Sound::Clip { clip, speed }, gain, muffle) => {
                let Some(Some(c)) = self.bank.get(clip.0 as usize) else { return };
                if self.clips.len() >= MAX_VOICES {
                    self.clips.remove(0);
                }
                let step = f64::from(c.rate) / f64::from(rate) * f64::from(speed.clamp(0.05, 20.0));
                self.clips.push(ClipVoice { clip: c.clone(), pos: 0.0, step, gain, muffle_k: muffle_k(muffle, rate), filt: Muffle::default() });
            }
            Msg::Play(sound, gain, muffle) => {
                if self.voices.len() >= MAX_VOICES {
                    self.voices.remove(0);
                }
                self.seed = self.seed.wrapping_add(1);
                let mut v = Voice::new(sound, gain, self.seed, rate);
                v.muffle_k = muffle_k(muffle, rate);
                self.voices.push(v);
            }
            Msg::Beds(g) => self.beds.target = g,
            Msg::Clip(id, clip) => {
                let i = id.0 as usize;
                if self.bank.len() <= i {
                    self.bank.resize(i + 1, None);
                }
                self.bank[i] = Some(clip);
            }
            Msg::Env(a) => {
                self.under.target = a.underwater.clamp(0.0, 1.0);
                self.reverb.time.target = a.reverb_s.max(0.0);
                self.reverb.mix.target = a.reverb_mix.clamp(0.0, 1.0);
                self.reverb.set_size(a.room_m / 4.0);
            }
            Msg::Music { rx, rate: src, channels, fade_s } => {
                for t in &mut self.tracks {
                    t.fade_to(0.0, fade_s, rate);
                }
                let mut t = Track {
                    rx,
                    channels: channels.max(1) as usize,
                    step: f64::from(src) / f64::from(rate),
                    buf: VecDeque::new(),
                    pos: 0.0,
                    level: 0.0,
                    target: 0.0,
                    fade: 1.0,
                    ended: false,
                };
                t.fade_to(1.0, fade_s, rate);
                self.tracks.push(t);
            }
            Msg::StopMusic { fade_s } => {
                for t in &mut self.tracks {
                    t.fade_to(0.0, fade_s, rate);
                }
            }
            Msg::MusicVolume(v) => self.music_gain.target = v.clamp(0.0, 1.0),
        }
    }

    /// Mix into an interleaved buffer of `channels` channels.
    fn render(&mut self, out: &mut [f32], channels: usize) {
        let rate = self.rate;
        for frame in out.chunks_mut(channels) {
            let u = self.under.step(0.12, rate);
            let pitch = dsp::underwater_pitch(u);
            let mut dry = self.beds.sample(rate);
            for v in &mut self.voices {
                if v.n >= v.len {
                    continue;
                }
                v.pitch = v.base_pitch * pitch;
                let s = v.sample(rate);
                let s = if v.muffle_k < 1.0 { v.filt.run([s, s], v.muffle_k)[0] } else { s };
                dry[0] += s * v.gain[0];
                dry[1] += s * v.gain[1];
            }
            for c in &mut self.clips {
                if !c.done() {
                    let s = c.sample(pitch);
                    dry[0] += s[0];
                    dry[1] += s[1];
                }
            }
            if u > 1e-3 {
                let k = lowpass_k(dsp::underwater_hz(u), rate);
                let m = self.under_filter.run(dry, k);
                let g = 1.0 - 0.25 * u;
                dry = [m[0] * g, m[1] * g];
            } else {
                self.under_filter.run(dry, 1.0);
            }
            let wet = self.reverb.run(0.5 * (dry[0] + dry[1]));
            let mut s = [dry[0] + wet[0], dry[1] + wet[1]];
            let mg = self.music_gain.step(0.1, rate);
            for t in &mut self.tracks {
                let m = t.sample();
                s[0] += m[0] * mg;
                s[1] += m[1] * mg;
            }
            if channels == 1 {
                frame[0] = 0.5 * (s[0] + s[1]);
            } else {
                frame[0] = s[0];
                frame[1] = s[1];
                for x in &mut frame[2..] {
                    *x = 0.0;
                }
            }
        }
        self.voices.retain(|v| v.n < v.len);
        self.clips.retain(|c| !c.done());
        self.tracks.retain(|t| !t.finished());
        // soft limit, so many loud sounds at once do not clip harshly
        for s in out.iter_mut() {
            *s = s.tanh();
        }
    }
}

/// The occlusion filter's coefficient for `muffle` (1: open).
fn muffle_k(muffle: f32, rate: f32) -> f32 {
    if muffle <= 1e-3 {
        1.0
    } else {
        lowpass_k(dsp::occluded_hz(muffle), rate)
    }
}

/// Decode `path` on a thread of its own into blocks for a [`Track`], over
/// and over when `looped`. The thread ends when the track is dropped.
#[cfg_attr(not(feature = "audio"), allow(dead_code))]
fn music_thread(path: std::path::PathBuf, looped: bool) -> Result<(Receiver<Vec<f32>>, u32, u16), String> {
    let first = decode::Stream::open(&path)?;
    let (rate, channels) = (first.rate, first.channels);
    // about a second and a half ahead
    let (tx, rx) = sync_channel::<Vec<f32>>(16);
    std::thread::Builder::new()
        .name("music".into())
        .spawn(move || {
            let mut s = first;
            loop {
                match s.next_block() {
                    Ok(Some(block)) => {
                        if tx.send(block).is_err() {
                            return;
                        }
                    }
                    Ok(None) if looped => match decode::Stream::open(&path) {
                        Ok(again) => s = again,
                        Err(_) => return,
                    },
                    Ok(None) => return,
                    Err(e) => {
                        eprintln!("music {}: {e}", path.display());
                        return;
                    }
                }
            }
        })
        .map_err(|e| format!("cannot start the music thread: {e}"))?;
    Ok((rx, rate, channels))
}

/// How loud the beds play: still water, flowing water, rain and fire, each as the
/// gains for the left and right ear (see [`Ambience::gains`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ambience {
    /// Still water nearby, 0..1, and where most of it is (global cells).
    pub calm: f32,
    pub calm_at: Option<Vec3>,
    /// Flowing water nearby, 0..1, and where most of it is.
    pub flow: f32,
    pub flow_at: Option<Vec3>,
    /// Rain, 0..1, all around.
    pub rain: f32,
    /// Fires burning nearby, 0..1, and where most of them are.
    pub fire: f32,
    pub fire_at: Option<Vec3>,
    /// Wind about the ears, 0..1.
    pub wind: f32,
    /// The ground, or a whirlwind near by, rumbling, 0..1.
    pub rumble: f32,
}

/// Bed gains, left and right: still water, flowing water, rain, fire, wind,
/// rumble.
pub type BedGains = [[f32; 2]; BEDS];
const BEDS: usize = 6;

impl Ambience {
    /// The beds' gains as heard from `camera`.
    pub fn gains(&self, camera: &Camera, cells_per_metre: f32, master: f32) -> BedGains {
        // these beds are placed like sounds, but never quite to one side:
        // water is spread out, and a fire lights up a whole room
        let at = |level: f32, at: Option<Vec3>| {
            let ev = SoundEvent::new(Sound::Swim, at, level);
            let g = place(&ev, camera, cells_per_metre, master).unwrap_or([0.0; 2]);
            let mid = 0.5 * (g[0] + g[1]);
            [0.6 * g[0] + 0.4 * mid, 0.6 * g[1] + 0.4 * mid]
        };
        let [r, wind, rumble] = [self.rain, self.wind, self.rumble].map(|v| v.clamp(0.0, 1.0) * master * std::f32::consts::FRAC_1_SQRT_2);
        [
            at(self.calm.clamp(0.0, 1.0) * 0.3, self.calm_at),
            at(self.flow.clamp(0.0, 1.0) * 0.5, self.flow_at),
            [r, r],
            at(self.fire.clamp(0.0, 1.0) * 0.55, self.fire_at),
            [wind; 2],
            [rumble; 2],
        ]
    }
}

/// The beds: generators that run all the time, faded to the gains given.
struct Beds {
    gain: BedGains,
    target: BedGains,
    rng: u32,
    t: f32,
    lp: [f32; 13],
    crackle: Crackle,
    bubbles: [Bubbles; 2],
    drop: f32,
}

impl Beds {
    fn new() -> Self {
        Self {
            gain: [[0.0; 2]; BEDS],
            target: [[0.0; 2]; BEDS],
            rng: 0x5EED_1234,
            t: 0.0,
            lp: [0.0; 13],
            crackle: Crackle::default(),
            bubbles: [Bubbles::default(); 2],
            drop: 0.0,
        }
    }

    /// One frame: left and right.
    fn sample(&mut self, rate: f32) -> [f32; 2] {
        // fade towards the targets over about a quarter second
        let k = 1.0 - (-1.0 / (0.25 * rate)).exp();
        let mut quiet = true;
        for (g, t) in self.gain.iter_mut().zip(&self.target) {
            for c in 0..2 {
                g[c] += k * (t[c] - g[c]);
                quiet &= g[c].abs() < 1e-4;
            }
        }
        if quiet {
            return [0.0; 2];
        }
        self.t += 1.0 / rate;
        let t = self.t;
        let tau = std::f32::consts::TAU;
        let lp = |hz: f32| 1.0 - (-tau * hz / rate).exp();
        let noise = next(&mut self.rng) * 2.0 - 1.0;
        let mut out = [0.0; 2];
        // still water: a soft low wash in slow swells, now and then a plip
        // (kept dark and gentle: a steady hiss beside a lake tires the ear)
        if self.gain[0][0] + self.gain[0][1] > 1e-4 {
            self.lp[0] += lp(600.0) * (noise - self.lp[0]);
            self.lp[1] += lp(120.0) * (self.lp[0] - self.lp[1]);
            let swell = (0.5 + 0.5 * (t * 0.9).sin() * (t * 0.37 + 1.0).sin()).powi(2);
            let plip = self.bubbles[0].sample(&mut self.rng, rate, 1.2, (900.0, 2200.0), 0.08);
            let v = (self.lp[0] - self.lp[1]) * 1.6 * (0.15 + 0.85 * swell) + plip;
            out[0] += v * self.gain[0][0];
            out[1] += v * self.gain[0][1];
        }
        // flowing water: a murmur with bubbles (a brook), its highs rolled
        // off well below the hiss of the old version
        if self.gain[1][0] + self.gain[1][1] > 1e-4 {
            self.lp[2] += lp(1500.0) * (noise - self.lp[2]);
            self.lp[3] += lp(220.0) * (self.lp[2] - self.lp[3]);
            let surge = 0.75 + 0.25 * (t * 0.7).sin() * (t * 1.9 + 2.0).sin();
            let bub = self.bubbles[1].sample(&mut self.rng, rate, 14.0, (700.0, 2000.0), 0.12);
            let v = (self.lp[2] - self.lp[3]) * 1.2 * surge + bub;
            out[0] += v * self.gain[1][0];
            out[1] += v * self.gain[1][1];
        }
        // rain: a hiss with drops ticking on leaves and ground
        if self.gain[2][0] + self.gain[2][1] > 1e-4 {
            self.lp[4] += lp(6500.0) * (noise - self.lp[4]);
            self.lp[5] += lp(900.0) * (self.lp[4] - self.lp[5]);
            let level = 0.5 * (self.gain[2][0] + self.gain[2][1]);
            if next(&mut self.rng) < (60.0 + 400.0 * level) / rate {
                self.drop = 0.2 + 0.6 * next(&mut self.rng);
            }
            self.drop *= (-1.0 / (0.003 * rate)).exp();
            let v = (self.lp[4] - self.lp[5]) * (0.35 + self.drop);
            out[0] += v * self.gain[2][0];
            out[1] += v * self.gain[2][1];
        }
        // fire: a low flutter of burning gas, and wood snapping in fits
        if self.gain[3][0] + self.gain[3][1] > 1e-4 {
            self.lp[6] += lp(420.0) * (noise - self.lp[6]);
            self.lp[7] += lp(70.0) * (self.lp[6] - self.lp[7]);
            let flutter = 0.55 + 0.25 * (t * 23.0 + 3.0 * (t * 1.7).sin()).sin() * (t * 2.9).sin() + 0.2 * (t * 7.3).sin();
            let v = (self.lp[6] - self.lp[7]) * 1.5 * flutter + self.crackle.sample(&mut self.rng, rate);
            out[0] += v * self.gain[3][0];
            out[1] += v * self.gain[3][1];
        }
        // wind: noise that howls round edges, higher and harder in a gust
        // that goes from one ear to the other
        if self.gain[4][0] + self.gain[4][1] > 1e-4 {
            let level = (0.7 * (self.gain[4][0] + self.gain[4][1])).min(1.0);
            let gust = 0.55 + 0.25 * (t * 0.83 + 2.0 * (t * 0.31).sin()).sin() + 0.2 * (t * 2.1 + (t * 0.57).sin()).sin();
            // a resonant pair at the howl's pitch
            let hz = 170.0 + 620.0 * level * gust;
            let f = 2.0 * (std::f32::consts::PI * hz / rate).sin();
            self.lp[8] += f * self.lp[9];
            self.lp[9] += f * (noise * 0.35 - self.lp[8] - 0.30 * self.lp[9]);
            self.lp[10] += lp(260.0 + 500.0 * level) * (noise - self.lp[10]);
            let v = (self.lp[9] * 0.55 + self.lp[10] * 1.1) * (0.35 + 0.9 * gust);
            let side = 0.18 * (t * 0.47).sin();
            out[0] += v * self.gain[4][0] * (1.0 - side);
            out[1] += v * self.gain[4][1] * (1.0 + side);
        }
        // rumble: the ground itself, and all that is loose on it rattling
        if self.gain[5][0] + self.gain[5][1] > 1e-4 {
            self.lp[11] += lp(75.0) * (noise - self.lp[11]);
            self.lp[12] += lp(900.0) * (noise - self.lp[12]);
            let throb = 0.65 + 0.35 * (t * 19.0 + 2.0 * (t * 3.1).sin()).sin();
            let rattle = self.lp[12] * (t * 57.0 + 3.0 * (t * 7.0).sin()).sin().max(0.0).powi(6);
            let v = (self.lp[11] * 6.5 * throb + rattle * 0.55).clamp(-1.0, 1.0);
            out[0] += v * self.gain[5][0];
            out[1] += v * self.gain[5][1];
        }
        out
    }
}

/// Uniform 0..1 from a xorshift state.
fn next(s: &mut u32) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    (*s >> 8) as f32 / (1u32 << 24) as f32
}

/// Gains for the left and right ear of a sound at `at`, heard from `camera`.
/// `None` when it is too quiet to play. A muffled sound is up to half as
/// loud as well.
pub fn place(ev: &SoundEvent, camera: &Camera, cells_per_metre: f32, master: f32) -> Option<[f32; 2]> {
    let (mut gain, mut pan) = (ev.volume * master * (1.0 - 0.5 * ev.muffle.clamp(0.0, 1.0)), 0.0);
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

/// What the window layer hands over each frame, as messages for the mix:
/// new clips, the sounds (placed, muffled), the beds, the surroundings and
/// the music.
#[cfg_attr(not(feature = "audio"), allow(dead_code))]
fn messages(e: &mut crate::Engine) -> Vec<Msg> {
    let mut out: Vec<Msg> = e.sound.new_clips().into_iter().map(|(id, c)| Msg::Clip(id, c)).collect();
    let (cpm, master) = (crate::Engine::cells_per_metre(), e.volume);
    for ev in e.take_sounds() {
        if let Some(gain) = place(&ev, &e.camera, cpm, master) {
            out.push(Msg::Play(ev.sound, gain, ev.muffle));
        }
    }
    out.push(Msg::Beds(e.ambience.gains(&e.camera, cpm, master * e.ambience_volume)));
    out.push(Msg::Env(e.sound.acoustics));
    for cmd in std::mem::take(&mut e.sound.music) {
        match cmd {
            MusicCmd::Play { path, fade_s, looped } => match music_thread(path, looped) {
                Ok((rx, rate, channels)) => out.push(Msg::Music { rx, rate, channels, fade_s }),
                Err(err) => e.status = format!("music: {err}"),
            },
            MusicCmd::Stop { fade_s } => out.push(Msg::StopMusic { fade_s }),
        }
    }
    out.push(Msg::MusicVolume(master * e.sound.music_volume));
    out
}

/// Without a sound device: empty the engine's queues all the same.
pub fn drain(e: &mut crate::Engine) {
    e.sound.new_clips();
    e.sounds.clear();
    e.sound.music.clear();
}

/// The output stream. Dropping it stops the sound.
#[cfg(feature = "audio")]
pub struct Audio {
    _stream: cpal::Stream,
    send: std::sync::mpsc::Sender<Msg>,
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
        let (send, recv) = std::sync::mpsc::channel();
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
        recv: Receiver<Msg>,
        channels: usize,
        rate: f32,
    ) -> Result<cpal::Stream, String> {
        let mut mixer = Mixer::new(rate);
        let mut buf: Vec<f32> = Vec::new();
        device
            .build_output_stream(
                *config,
                move |data: &mut [T], _| {
                    while let Ok(msg) = recv.try_recv() {
                        mixer.handle(msg);
                    }
                    buf.resize(data.len(), 0.0);
                    mixer.render(&mut buf, channels);
                    for (d, s) in data.iter_mut().zip(&buf) {
                        *d = T::from_sample(*s);
                    }
                },
                |e| eprintln!("sound: {e}"),
                None,
            )
            .map_err(|e| e.to_string())
    }

    /// Hand the engine's sounds, beds, surroundings and music to the mix
    /// (once a frame).
    pub fn update(&self, e: &mut crate::Engine) {
        for m in messages(e) {
            let _ = self.send.send(m);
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
    pub fn update(&self, e: &mut crate::Engine) {
        drain(e);
    }
    pub fn rate(&self) -> f32 {
        48000.0
    }
}

/// Render `sound` alone into mono samples at `rate` (for tests and tools).
pub fn render(sound: Sound, rate: f32) -> Vec<f32> {
    let mut m = Mixer::new(rate);
    m.voices.push(Voice::new(sound, [1.0, 1.0], 7, rate));
    let len = m.voices[0].len as usize;
    let mut out = vec![0.0; len * 2];
    m.render(&mut out, 2);
    out.chunks(2).map(|f| f[0]).collect()
}

/// Render `seconds` of the beds alone at these gains, left channel (for
/// tests and tools).
pub fn render_beds(gains: BedGains, seconds: f32, rate: f32) -> Vec<f32> {
    let mut m = Mixer::new(rate);
    m.beds.target = gains;
    let mut out = vec![0.0; (seconds * rate) as usize * 2];
    m.render(&mut out, 2);
    out.chunks(2).map(|f| f[0]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sound_is_audible_finite_and_ends() {
        let all = [
            Sound::Dig,
            Sound::Chop,
            Sound::Earth,
            Sound::Clay { cut: true },
            Sound::Clay { cut: false },
            Sound::Place,
            Sound::Step { hardness: 0.0 },
            Sound::Step { hardness: 1.0 },
            Sound::Land { strength: 1.0 },
            Sound::Jump,
            Sound::Impact { strength: 1.0, weight: 0.0 },
            Sound::Impact { strength: 0.3, weight: 1.0 },
            Sound::Splash { strength: 1.0 },
            Sound::Splash { strength: 0.1 },
            Sound::Swim,
            Sound::Throw,
            Sound::Pick,
            Sound::Blast { strength: 1.0 },
            Sound::Blast { strength: 0.0 },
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

    /// The water beds stay soft: little of their energy is in the highs
    /// (brightness: RMS of the sample-to-sample change over the RMS; the
    /// rain's hiss is about 1.15) and they are quieter than the rain at
    /// equal gain.
    #[test]
    fn water_beds_are_soft() {
        let rate = 48000.0;
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let bed = |k: usize| {
            let mut g = [[0.0; 2]; BEDS];
            g[k] = [0.5, 0.5];
            let x = render_beds(g, 4.0, rate);
            let x = &x[x.len() / 4..];
            let d: Vec<f32> = x.windows(2).map(|w| w[1] - w[0]).collect();
            (rms(x), rms(&d) / rms(x))
        };
        let (calm, flow, rain) = (bed(0), bed(1), bed(2));
        // (the earlier hissing beds measured 0.70 and 0.97)
        assert!(calm.1 < 0.5 && flow.1 < 0.75, "calm {calm:?} flow {flow:?}");
        assert!(calm.0 < rain.0 && flow.0 < rain.0, "calm {calm:?} flow {flow:?} rain {rain:?}");
    }

    #[test]
    fn beds_play_at_their_levels() {
        let rate = 48000.0;
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let silent = render_beds([[0.0; 2]; BEDS], 0.5, rate);
        assert!(silent.iter().all(|v| *v == 0.0));
        for k in 0..BEDS {
            let mut g = [[0.0; 2]; BEDS];
            g[k] = [0.5, 0.5];
            let x = render_beds(g, 1.0, rate);
            assert!(x.iter().all(|v| v.is_finite() && v.abs() <= 1.0), "bed {k}");
            // faded in by the second half
            let r = rms(&x[x.len() / 2..]);
            assert!(r > 0.01, "bed {k}: rms {r}");
        }
        // far water is quieter, rain is the same everywhere
        let cam = Camera::look_at(Vec3::ZERO, Vec3::X, 70.0);
        let a = |at: Vec3| {
            Ambience { calm: 1.0, calm_at: Some(at), flow: 1.0, flow_at: Some(at), rain: 0.5, fire: 1.0, fire_at: Some(at), wind: 0.0, rumble: 0.0 }
                .gains(&cam, 10.0, 1.0)
        };
        let (near, far) = (a(Vec3::new(20.0, 0.0, 0.0)), a(Vec3::new(300.0, 0.0, 0.0)));
        assert!(far[1][0] < 0.5 * near[1][0] && far[3][0] < 0.5 * near[3][0] && far[2] == near[2]);
    }

    #[test]
    fn far_and_side_sounds() {
        let cam = Camera::look_at(Vec3::ZERO, Vec3::X, 70.0);
        let at = |p: Vec3| SoundEvent::new(Sound::Dig, Some(p), 1.0);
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

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    /// Render `seconds` of a mixer, left channel.
    fn run(m: &mut Mixer, seconds: f32) -> Vec<f32> {
        let mut out = vec![0.0; (seconds * m.rate) as usize * 2];
        m.render(&mut out, 2);
        out.chunks(2).map(|f| f[0]).collect()
    }

    #[test]
    fn a_clip_plays_at_the_output_rate_and_ends() {
        let mut m = Mixer::new(48000.0);
        let clip = decode::decode(&decode::tests::wav(24000, 1, 2400, 300.0, false)).unwrap();
        m.handle(Msg::Clip(ClipId(0), Arc::new(clip)));
        m.handle(Msg::Play(Sound::Clip { clip: ClipId(0), speed: 1.0 }, [1.0, 1.0], 0.0));
        // a clip not loaded is skipped
        m.handle(Msg::Play(Sound::Clip { clip: ClipId(5), speed: 1.0 }, [1.0, 1.0], 0.0));
        let x = run(&mut m, 0.2);
        // 0.1 s of clip at 24 kHz is 4800 frames at 48 kHz
        let last = x.iter().rposition(|v| v.abs() > 1e-4).unwrap();
        assert!((4700..=4800).contains(&last), "ends at {last}");
        assert!(rms(&x[..4700]) > 0.2);
        assert!(m.clips.is_empty());
        // twice the speed: half as long
        m.handle(Msg::Play(Sound::Clip { clip: ClipId(0), speed: 2.0 }, [1.0, 1.0], 0.0));
        let x = run(&mut m, 0.2);
        let last = x.iter().rposition(|v| v.abs() > 1e-4).unwrap();
        assert!((2300..=2400).contains(&last), "ends at {last}");
    }

    /// With the head under water a bright sound is muffled; a source behind
    /// rock likewise.
    #[test]
    fn water_and_rock_muffle() {
        let tone = Sound::Tone { hz: 4000.0, seconds: 0.5 };
        let level = |under: f32, muffle: f32| {
            let mut m = Mixer::new(48000.0);
            m.handle(Msg::Env(Acoustics { underwater: under, ..Default::default() }));
            m.handle(Msg::Play(tone, [1.0, 1.0], muffle));
            let x = run(&mut m, 0.5);
            rms(&x[12000..20000])
        };
        let (dry, under, behind) = (level(0.0, 0.0), level(1.0, 0.0), level(0.0, 1.0));
        assert!(dry > 0.2, "dry {dry}");
        assert!(under < 0.05 * dry, "under water {under} vs {dry}");
        assert!(behind < 0.3 * dry, "behind rock {behind} vs {dry}");
    }

    /// In a cave a short sound rings on; in the open it stops.
    #[test]
    fn a_cave_rings() {
        let tail = |a: Acoustics| {
            let mut m = Mixer::new(48000.0);
            m.handle(Msg::Env(a));
            // let the surroundings settle
            run(&mut m, 1.0);
            m.handle(Msg::Play(Sound::Place, [1.0, 1.0], 0.0));
            let x = run(&mut m, 1.0);
            rms(&x[(0.3 * 48000.0) as usize..(0.6 * 48000.0) as usize])
        };
        let open = tail(Acoustics::default());
        let cave = tail(Acoustics { reverb_s: 2.0, reverb_mix: 0.45, room_m: 12.0, ..Default::default() });
        assert!(open < 1e-4, "open {open}");
        assert!(cave > 5e-3, "cave {cave}");
    }

    #[test]
    fn music_fades_in_loops_and_fades_out() {
        let dir = std::env::temp_dir().join(format!("papinvox-music-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("song.wav");
        // half a second, looped
        std::fs::write(&path, decode::tests::wav(22050, 2, 11025, 220.0, false)).unwrap();
        let mut m = Mixer::new(48000.0);
        let (rx, rate, channels) = music_thread(path.clone(), true).unwrap();
        assert_eq!((rate, channels), (22050, 2));
        // (rendered here faster than it plays: decoded ahead, 2.5 s of it)
        let song: Vec<f32> = rx.iter().flatten().take(2 * 22050 * 5 / 2).collect();
        let (tx, rx) = sync_channel(1);
        tx.send(song).unwrap();
        m.handle(Msg::Music { rx, rate, channels, fade_s: 0.5 });
        m.handle(Msg::MusicVolume(1.0));
        let x = run(&mut m, 1.5);
        let early = rms(&x[2400..7200]);
        let late = rms(&x[(1.2 * 48000.0) as usize..]);
        assert!(early < 0.5 * late && late > 0.1, "early {early} late {late} (looped past the end)");
        m.handle(Msg::StopMusic { fade_s: 0.2 });
        let x = run(&mut m, 0.5);
        assert!(rms(&x[(0.3 * 48000.0) as usize..]) < 1e-4);
        assert!(m.tracks.is_empty());
        assert!(music_thread(dir.join("missing.ogg"), false).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
