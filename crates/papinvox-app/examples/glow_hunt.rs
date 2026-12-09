//! A small complete game: find the glowing crystals hidden in the valley
//! before the time runs out.
//!
//! ```text
//! cargo run --release -p papinvox-app --example glow_hunt
//! ```
//!
//! Walk up to a crystal to pick it up. The bottom of the screen says how far
//! the nearest one is and which way to turn. A round starts late in the
//! afternoon and night falls while it runs: the crystals then light up the
//! ground around them. Enter starts a new round with other hiding places;
//! F5 / F9 save and load the round, score and clock included.
//!
//! What it shows: placing things with edits at the start, per-tick game
//! logic (`Game::tick`), on-screen text (`Game::frame` and `engine.ui`),
//! sound (`Engine::play`), the time of day (`Engine::day`), light from a
//! glowing material, the game's own state in saves (`Game::save_data` /
//! `load_data`) and its own lines on the pause screen (`Game::help`).

use papinvox_app::prelude::*;
use papinvox_core::rng::Rng;
use papinvox_core::sim::DT;

/// Crystals to find in one round.
const CRYSTALS: usize = 10;
/// Seconds for a round.
const ROUND_S: f32 = 180.0;
/// How close the player has to come to pick one up, metres.
const PICK_M: f32 = 1.3;
/// The hour a round starts at, and real seconds per day: the three minutes
/// of a round take the sky from late afternoon into the night.
const START_HOUR: f32 = 17.5;
const DAY_S: f32 = 1440.0;

#[derive(Clone, Copy, PartialEq)]
enum State {
    Playing,
    Won,
    Lost,
}

struct Crystal {
    /// Lower corner of the crystal, global cells.
    at: IVec3,
    found: bool,
}

struct Hunt {
    seed: u32,
    crystals: Vec<Crystal>,
    /// The tick at which the round ends.
    end_tick: u64,
    state: State,
    /// Tick at which the last crystal was found (for the result).
    finished_tick: u64,
    /// The hour of the day when the round was saved.
    hour: f32,
}

/// A crystal's size in cells: 20 cm wide, 35 cm tall.
fn crystal_size() -> IVec3 {
    let m = Engine::cells_per_metre();
    IVec3::new((0.2 * m) as i32, (0.35 * m) as i32, (0.2 * m) as i32)
}

impl Hunt {
    fn new() -> Self {
        Self { seed: 1, crystals: Vec::new(), end_tick: 0, state: State::Playing, finished_tick: 0, hour: START_HOUR }
    }

    fn found(&self) -> usize {
        self.crystals.iter().filter(|c| c.found).count()
    }

    /// The centre of a crystal, global cells.
    fn centre(c: &Crystal) -> Vec3 {
        c.at.as_vec3() + crystal_size().as_vec3() * 0.5
    }

    /// Hide a new set of crystals on open ground (not in water, not on a
    /// tree top), spread out and away from the player, and restart the clock.
    fn new_round(&mut self, e: &mut Engine) {
        // take away what is left of the last round, quietly
        let sounds = e.controls.sounds;
        e.controls.sounds = false;
        for c in self.crystals.iter().filter(|c| !c.found) {
            e.edit(EditShape::Box { min: c.at, max: c.at + crystal_size() }, AIR);
        }
        let m = Engine::cells_per_metre();
        let size = e.size();
        let start = e.player.as_ref().map_or(e.camera.pos, |p| p.pos);
        let mut rng = Rng::new(self.seed as u64);
        self.crystals.clear();
        let ground = [ids::GRASS, ids::DIRT, ids::SAND, ids::STONE, ids::GRAVEL];
        let margin = (4.0 * m) as i32;
        for _ in 0..2000 {
            if self.crystals.len() == CRYSTALS {
                break;
            }
            let x = rng.range_i32(margin, size.x - margin);
            let z = rng.range_i32(margin, size.z - margin);
            let Some(y) = e.surface_y(x, z) else { continue };
            if !ground.contains(&e.sim.world.material(IVec3::new(x, y, z))) {
                continue;
            }
            let at = IVec3::new(x, y + 1, z);
            let far_from_start = at.as_vec3().distance(start) > 8.0 * m;
            let spread = self.crystals.iter().all(|c| c.at.as_vec3().distance(at.as_vec3()) > 10.0 * m);
            if far_from_start && spread {
                self.crystals.push(Crystal { at, found: false });
            }
        }
        for c in &self.crystals {
            e.edit(EditShape::Box { min: c.at, max: c.at + crystal_size() }, ids::GLOW);
        }
        e.controls.sounds = sounds;
        e.day = Some(DayNight::at(START_HOUR).lasting(DAY_S));
        self.end_tick = e.sim.tick + (ROUND_S / DT as f32) as u64;
        self.state = State::Playing;
        e.status = format!("Find the {} glowing crystals!", self.crystals.len());
    }

    /// Seconds left in the round.
    fn left_s(&self, e: &Engine) -> f32 {
        self.end_tick.saturating_sub(e.sim.tick) as f32 * DT as f32
    }

    /// The nearest crystal not yet found: distance in metres and which way
    /// to turn, in words.
    fn hint(&self, e: &Engine) -> Option<(f32, &'static str)> {
        let m = Engine::cells_per_metre();
        let (fwd, right, _) = e.camera.basis();
        let c = self.crystals.iter().filter(|c| !c.found).min_by(|a, b| {
            let (da, db) = (Self::centre(a).distance(e.camera.pos), Self::centre(b).distance(e.camera.pos));
            da.total_cmp(&db)
        })?;
        let d = Self::centre(c) - e.camera.pos;
        let flat = Vec3::new(d.x, 0.0, d.z);
        let angle = flat.dot(right).atan2(flat.dot(Vec3::new(fwd.x, 0.0, fwd.z))).to_degrees();
        let way = match angle {
            a if a.abs() < 25.0 => "straight ahead",
            a if a.abs() > 135.0 => "behind you",
            a if a > 0.0 && a < 75.0 => "ahead, to the right",
            a if a < 0.0 && a > -75.0 => "ahead, to the left",
            a if a > 0.0 => "to your right",
            _ => "to your left",
        };
        Some((d.length() / m, way))
    }
}

impl Game for Hunt {
    fn start(&mut self, e: &mut Engine) {
        // walking and looking only: no digging, building or carrying
        e.controls.editing = false;
        e.controls.carrying = false;
        self.new_round(e);
    }

    fn tick(&mut self, e: &mut Engine) {
        if self.state != State::Playing {
            return;
        }
        let m = Engine::cells_per_metre();
        let Some(feet) = e.player.as_ref().map(|p| p.pos) else { return };
        let mut picked = vec![];
        for c in self.crystals.iter_mut().filter(|c| !c.found) {
            if Self::centre(c).distance(feet + Vec3::Y * 0.5 * m) < PICK_M * m {
                c.found = true;
                picked.push(c.at);
            }
        }
        for at in picked {
            e.edit(EditShape::Box { min: at, max: at + crystal_size() }, AIR);
            e.play(Sound::Tone { hz: 880.0, seconds: 0.12 }, None, 0.8);
            e.play(Sound::Tone { hz: 1320.0, seconds: 0.25 }, None, 0.6);
            e.status = format!("{} of {} found", self.found(), self.crystals.len());
        }
        if self.found() == self.crystals.len() {
            self.state = State::Won;
            self.finished_tick = e.sim.tick;
            for (i, hz) in [660.0, 880.0, 1100.0, 1320.0].into_iter().enumerate() {
                e.play(Sound::Tone { hz, seconds: 0.2 + 0.15 * i as f32 }, None, 0.6);
            }
        } else if e.sim.tick >= self.end_tick {
            self.state = State::Lost;
            e.play(Sound::Tone { hz: 220.0, seconds: 0.6 }, None, 0.8);
        }
    }

    fn frame(&mut self, e: &mut Engine, _dt: f32) {
        self.hour = e.day.map_or(START_HOUR, |d| d.hour);
        if e.paused() {
            return;
        }
        let (w, h) = (e.ui.size.0 as f32, e.ui.size.1 as f32);
        let lh = e.ui.line_height();
        let gold = [1.0, 0.85, 0.4, 1.0];
        let white = [1.0, 1.0, 1.0, 1.0];
        // the clock, top centre, red in the last 20 seconds
        let left = self.left_s(e);
        let clock = format!("{}:{:02}", left as u32 / 60, left as u32 % 60);
        let red = self.state == State::Playing && left < 20.0;
        let s = e.ui.scale * 2;
        let tw = e.ui.text_size_scaled(&clock, s).0;
        e.ui.text_scaled((w - tw) * 0.5, lh, s, if red { [1.0, 0.35, 0.3, 1.0] } else { white }, &clock);
        // the score, top right
        let score = vec![format!("Crystals {} / {}", self.found(), self.crystals.len())];
        e.ui.panel(-lh, lh, &score, gold);
        match self.state {
            State::Playing => {
                if let Some((dist, way)) = self.hint(e) {
                    e.ui.text_centered(w * 0.5, h - 3.0 * lh, white, &format!("Nearest crystal: {dist:.0} m, {way}"));
                }
            }
            State::Won | State::Lost => {
                let lines = if self.state == State::Won {
                    let took = (self.finished_tick + (ROUND_S / DT as f32) as u64 - self.end_tick) as f32 * DT as f32;
                    vec![format!("You found all {} crystals in {took:.0} s!", self.crystals.len()), String::new(), "Enter: play again".into()]
                } else {
                    vec![format!("Time's up: {} of {} found.", self.found(), self.crystals.len()), String::new(), "Enter: play again".into()]
                };
                let width = lines.iter().map(|l| e.ui.text_size(l).0).fold(0.0, f32::max);
                e.ui.panel((w - width) * 0.5 - lh, h * 0.4, &lines, gold);
            }
        }
    }

    fn key(&mut self, e: &mut Engine, key: KeyCode, pressed: bool) {
        if pressed && key == KeyCode::Enter {
            self.seed = self.seed.wrapping_add(1);
            self.new_round(e);
        }
    }

    fn help(&self) -> Vec<(String, String)> {
        vec![("Walk up to one".into(), "pick up a crystal".into()), ("Enter".into(), "new round".into())]
    }

    /// The round as bytes: seed, state, clock and every crystal, then the
    /// hour of the day.
    fn save_data(&self) -> Vec<u8> {
        // (the hour is kept up to date in `frame`)
        let mut out = vec![];
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.push(self.state as u8);
        out.extend_from_slice(&self.end_tick.to_le_bytes());
        out.extend_from_slice(&self.finished_tick.to_le_bytes());
        out.extend_from_slice(&(self.crystals.len() as u32).to_le_bytes());
        for c in &self.crystals {
            for v in c.at.to_array() {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.push(c.found as u8);
        }
        out.extend_from_slice(&self.hour.to_le_bytes());
        out
    }

    fn load_data(&mut self, e: &mut Engine, data: &[u8]) {
        let mut r = Reader(data);
        let parsed = (|| {
            let seed = r.u32()?;
            let state = match r.u8()? {
                0 => State::Playing,
                1 => State::Won,
                _ => State::Lost,
            };
            let (end_tick, finished_tick) = (r.u64()?, r.u64()?);
            let n = r.u32()? as usize;
            let mut crystals = Vec::with_capacity(n.min(1000));
            for _ in 0..n {
                let at = IVec3::new(r.u32()? as i32, r.u32()? as i32, r.u32()? as i32);
                crystals.push(Crystal { at, found: r.u8()? != 0 });
            }
            let hour = r.f32().unwrap_or(START_HOUR);
            Some(Hunt { seed, crystals, end_tick, state, finished_tick, hour })
        })();
        match parsed {
            Some(h) => {
                e.day = Some(DayNight::at(h.hour).lasting(DAY_S));
                *self = h;
            }
            // a save from another game, or from before it had any state
            None => e.status = "the save holds no round; this one goes on".into(),
        }
    }
}

/// Little-endian numbers from the front of a byte slice.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*head)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take::<1>().map(|b| b[0])
    }
    fn u32(&mut self) -> Option<u32> {
        self.take().map(u32::from_le_bytes)
    }
    fn u64(&mut self) -> Option<u64> {
        self.take().map(u64::from_le_bytes)
    }
    fn f32(&mut self) -> Option<f32> {
        self.take().map(f32::from_le_bytes)
    }
}

fn main() -> Result<(), String> {
    let config = Config { title: "Glow hunt".into(), res: 2, ..Config::default() };
    run(config, || GenParams::at_res(papinvox_core::res()), Hunt::new())
}
