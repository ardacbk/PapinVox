//! What the world does to sound around the listener: water over the head,
//! the room or cave it stands in, and rock between it and a source. All of
//! it is measured on the game thread from the world (a few rays a quarter
//! second, three rays per sound) and handed to the mix with the sounds.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use glam::{IVec3, Vec3};

use super::decode::{self, Clip};
use super::{Sound, SoundEvent};
use crate::Engine;

/// The listener's surroundings, as the mix hears them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Acoustics {
    /// How far the head is under water, 0 (dry) to 1 (well under): sounds
    /// are muffled and play lower. The mix glides between levels, so
    /// crossing the surface is smooth.
    pub underwater: f32,
    /// Reverb decay time to -60 dB, seconds (0: open air).
    pub reverb_s: f32,
    /// Reverberant share of what is heard, 0..1.
    pub reverb_mix: f32,
    /// The mean distance to what the rays hit, metres (room size).
    pub room_m: f32,
}

/// Rays cast for the room: the six axes and the eight corners.
const ROOM_DIRS: usize = 14;
/// How far a room ray looks, metres.
const ROOM_REACH_M: f32 = 40.0;

fn room_dirs() -> [Vec3; ROOM_DIRS] {
    let mut d = [Vec3::ZERO; ROOM_DIRS];
    let axes = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];
    d[..6].copy_from_slice(&axes);
    for (i, k) in (0..8).enumerate() {
        let s = |b: i32| if k & b != 0 { 1.0 } else { -1.0 };
        d[6 + i] = Vec3::new(s(1), s(2), s(4)).normalize();
    }
    d
}

/// Distance to the first solid cell along a ray from `o`, cells.
fn ray(e: &Engine, o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
    e.grid().raycast(o, d, 4096).hit().map(|h| h.t).filter(|&t| t <= reach)
}

/// Measure the listener's surroundings at the camera.
pub fn measure(e: &Engine) -> Acoustics {
    let cpm = Engine::cells_per_metre();
    let eye = e.camera.pos;
    // water: how far the surface is above the eye, 20 cm cells
    let w = (2 * papinvox_core::res()) as f32;
    let wc = papinvox_core::water::wcell(eye.floor().as_ivec3());
    let level = |c: IVec3| (e.sim.water.vol(c) as f32 / papinvox_core::water::FULL as f32).min(1.0);
    let surface = if level(wc + IVec3::Y) > 0.0 { (wc.y + 1) as f32 * w + level(wc + IVec3::Y) * w } else { wc.y as f32 * w + level(wc) * w };
    let depth_m = if level(wc) > 0.0 { (surface - eye.y) / cpm } else { -1.0 };
    let underwater = ((depth_m + 0.04) / 0.12).clamp(0.0, 1.0);
    // the room: what share of the rays end on something, and how far
    let reach = ROOM_REACH_M * cpm;
    let mut hits = 0;
    let mut sum = 0.0;
    for d in room_dirs() {
        if let Some(t) = ray(e, eye, d, reach) {
            hits += 1;
            sum += t / cpm;
        }
    }
    let closed = hits as f32 / ROOM_DIRS as f32;
    let room_m = if hits > 0 { sum / hits as f32 } else { ROOM_REACH_M };
    // open ground hits only the rays that point down (5 of 14)
    let enclosure = ((closed - 0.45) / 0.5).clamp(0.0, 1.0);
    let enclosure = enclosure * enclosure * (3.0 - 2.0 * enclosure);
    // larger rooms ring longer (a 4 m room about 0.6 s, a 20 m cave 2 s)
    let reverb_s = if enclosure > 0.0 { (0.3 + 0.085 * room_m).clamp(0.3, 3.0) } else { 0.0 };
    Acoustics { underwater, reverb_s, reverb_mix: 0.45 * enclosure, room_m }
}

/// How much solid ground is between the listener and a sound at `at`,
/// 0 (a clear line) to 1: three rays, to the source and to 50 cm and 1 m
/// above it, each blocked or not. The cells right round the source do not
/// count (a sound of digging sits in the cell being dug).
pub fn occlusion(e: &Engine, at: Vec3) -> f32 {
    let cpm = Engine::cells_per_metre();
    let o = e.camera.pos;
    let mut blocked = 0;
    for up in [0.0, 0.5, 1.0] {
        let to = at + Vec3::Y * up * cpm;
        let d = to - o;
        let dist = d.length();
        if dist < 1.0 || dist > 60.0 * cpm {
            return 0.0;
        }
        let margin = (0.6 * cpm).max(2.0);
        if ray(e, o, d / dist, dist - margin).is_some() {
            blocked += 1;
        }
    }
    blocked as f32 / 3.0
}

/// A decoded sound file loaded with [`Engine::load_sound`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClipId(pub u32);

/// A change of the music track.
#[derive(Clone, Debug, PartialEq)]
pub enum MusicCmd {
    /// Start this file, fading in over `fade_s` while the track before
    /// fades out; `looped` starts it again at the end.
    Play { path: PathBuf, fade_s: f32, looped: bool },
    /// Fade the track out over `fade_s` and stop it.
    Stop { fade_s: f32 },
}

/// Sound files, music and the listener's surroundings, on the engine side.
#[derive(Clone, Debug)]
pub struct SoundState {
    /// The surroundings as last measured (every quarter second).
    pub acoustics: Acoustics,
    /// Music level, 0..1 (times [`Engine::volume`]).
    pub music_volume: f32,
    clips: Vec<Arc<Clip>>,
    by_path: HashMap<PathBuf, ClipId>,
    /// Clips the window layer has passed to the mix.
    pub(crate) sent: usize,
    pub(crate) music: Vec<MusicCmd>,
    playing: Option<PathBuf>,
}

impl Default for SoundState {
    fn default() -> Self {
        Self { acoustics: Acoustics::default(), music_volume: 0.6, clips: vec![], by_path: HashMap::new(), sent: 0, music: vec![], playing: None }
    }
}

impl SoundState {
    /// A loaded clip.
    pub fn clip(&self, id: ClipId) -> Option<&Arc<Clip>> {
        self.clips.get(id.0 as usize)
    }

    /// Clips loaded since the last call, with their ids (for the mix).
    pub(crate) fn new_clips(&mut self) -> Vec<(ClipId, Arc<Clip>)> {
        let out = self.clips[self.sent..].iter().enumerate().map(|(i, c)| (ClipId((self.sent + i) as u32), c.clone())).collect();
        self.sent = self.clips.len();
        out
    }

    /// The music file playing (or fading in), if any.
    pub fn music_playing(&self) -> Option<&Path> {
        self.playing.as_deref()
    }
}

impl Engine {
    /// Load a WAV or Ogg Vorbis file for [`Engine::play_clip`]. The same
    /// path loads once; later calls give the same id.
    pub fn load_sound(&mut self, path: impl AsRef<Path>) -> Result<ClipId, String> {
        let path = path.as_ref();
        if let Some(&id) = self.sound.by_path.get(path) {
            return Ok(id);
        }
        let clip = decode::load(path)?;
        Ok(self.add_clip(clip, Some(path.to_path_buf())))
    }

    /// Add a clip decoded by the game ([`decode::decode`] or its own
    /// samples) for [`Engine::play_clip`].
    pub fn add_clip(&mut self, clip: Clip, path: Option<PathBuf>) -> ClipId {
        let id = ClipId(self.sound.clips.len() as u32);
        self.sound.clips.push(Arc::new(clip));
        if let Some(p) = path {
            self.sound.by_path.insert(p, id);
        }
        id
    }

    /// Play a loaded clip at `at` (global cells; `None` at the listener),
    /// `volume` 1 being its full level at the listener, `speed` 1 its own
    /// pitch (2 is an octave up and twice as fast).
    pub fn play_clip(&mut self, clip: ClipId, at: Option<Vec3>, volume: f32, speed: f32) {
        self.play(Sound::Clip { clip, speed }, at, volume);
    }

    /// Load (once) and play a WAV or Ogg Vorbis file.
    pub fn play_file(&mut self, path: impl AsRef<Path>, at: Option<Vec3>, volume: f32) -> Result<ClipId, String> {
        let id = self.load_sound(path)?;
        self.play_clip(id, at, volume, 1.0);
        Ok(id)
    }

    /// Play a music file (WAV or Ogg Vorbis, read as it plays), fading in
    /// over `fade_s` seconds while the track before fades out. The file is
    /// checked here; the error says why it cannot be played.
    pub fn play_music(&mut self, path: impl AsRef<Path>, fade_s: f32, looped: bool) -> Result<(), String> {
        let path = path.as_ref().to_path_buf();
        decode::Stream::open(&path)?;
        self.sound.playing = Some(path.clone());
        self.sound.music.push(MusicCmd::Play { path, fade_s: fade_s.max(0.0), looped });
        Ok(())
    }

    /// Fade the music out over `fade_s` seconds.
    pub fn stop_music(&mut self, fade_s: f32) {
        self.sound.playing = None;
        self.sound.music.push(MusicCmd::Stop { fade_s: fade_s.max(0.0) });
    }

    /// The sounds queued this frame, each with how much ground lies
    /// between it and the listener ([`SoundEvent::muffle`]); the queue is
    /// emptied. The window layer calls it once a frame.
    pub fn take_sounds(&mut self) -> Vec<SoundEvent> {
        let mut out = std::mem::take(&mut self.sounds);
        for ev in &mut out {
            if let Some(at) = ev.at {
                ev.muffle = ev.muffle.max(occlusion(self, at));
            }
        }
        out
    }

    /// Measure [`SoundState::acoustics`] now (the engine does it every
    /// quarter second while not paused).
    pub fn measure_acoustics(&mut self) {
        self.sound.acoustics = measure(self);
    }
}
