//! Bad weather and shaking ground ([`papinvox_core::nature`]) as the player
//! meets them: how they look and sound, and how they push a walker about.

use super::*;
use papinvox_core::strain::Loaded;
use papinvox_core::VOXEL_M;

/// Metres a second that sound goes.
const SOUND_MS: f32 = 340.0;
/// The grip of a pair of shoes: what they hold against, m/s².
const GRIP_MS2: f32 = 5.6;
/// The ground does not carry the eye further than this from its place,
/// metres.
const CARRIES_M: f32 = 0.22;
/// So many faces are marked in the view of loads, the most loaded ones.
const GAUGES: usize = 1_500;

#[derive(Default)]
pub(super) struct Storm {
    /// The light of the last bolt, 0..1.
    flash: f32,
    /// How thick the air is with snow (see [`papinvox_render::Storm`]).
    snow: f32,
    /// How much earth the water carries, 0..1.
    silt: f32,
    /// Thunder on its way: seconds until it is here, from where, how far.
    thunder: Vec<(f32, Vec3, f32)>,
    /// How the walker is being carried off, m/s.
    blown: Vec3,
    /// How firmly the walker stands on the ground, 0..1.
    footing: f32,
    /// The view of loads, and the tick it was looked up at.
    gauges: Vec<Loaded>,
    looked: u64,
    /// The next groan of what is about to give way is heard no earlier.
    groans: u64,
}

impl Engine {
    /// After each tick: lightning, and what cracks.
    pub(super) fn storm_tick(&mut self) {
        self.effects.strikes(&self.sim);
        let tick = self.sim.tick;
        for f in self.sim.nature.flashes.clone() {
            let far = f.at.distance(self.camera.pos) * VOXEL_M;
            self.storm.flash = self.storm.flash.max(1.0 / (1.0 + (far / 90.0).powi(2)));
            self.storm.thunder.push((far / SOUND_MS, f.at, (far / 600.0).min(1.0)));
        }
        if !self.sim.strain.on() {
            return;
        }
        // the largest breaks of the tick are heard; many come at once
        let mut breaks: Vec<_> = self.sim.blows.iter().map(|b| (b.broken, b.at, b.material)).collect();
        breaks.sort_unstable_by_key(|b| std::cmp::Reverse(b.0));
        for (broken, at, material) in breaks.into_iter().take(3) {
            let loud = (broken as f32 / 400.0).sqrt().clamp(0.15, 1.0);
            let wood = papinvox_core::material::fracture(material) == papinvox_core::material::Fracture::Splinter;
            self.builtin_sound(if wood { Sound::Chop } else { Sound::Dig }, Some(at), loud);
            if loud > 0.5 {
                self.builtin_sound(Sound::Blast { strength: 0.25 * loud }, Some(at), 0.5 * loud);
            }
        }
        if tick >= self.storm.groans && !self.sim.nature.still() {
            self.storm.groans = tick + 25 + tick * 7 % 31;
            let near = |s: &(Vec3, f32, MaterialId)| s.0.distance(self.camera.pos) * VOXEL_M < 40.0;
            if let Some((at, usage, material)) = self.sim.strain.strained(&self.sim.world, 0.6).filter(near) {
                let wood = papinvox_core::material::fracture(material) == papinvox_core::material::Fracture::Splinter;
                self.builtin_sound(Sound::Strain { wood }, Some(at), (usage - 0.4).clamp(0.2, 0.8));
            }
        }
    }

    /// Once a frame: what the picture and the ears get of it.
    pub(super) fn storm_frame(&mut self) {
        let dt = self.settings.dt;
        let (nature, tick) = (&self.sim.nature, self.sim.tick);
        let wind = nature.mean_wind(tick);
        let vortex = nature.vortices(tick).map(|v| v.speed / 50.0).fold(0.0, f32::max);
        let rain = (nature.rain() / 60.0).min(1.0);
        let falls = (nature.snowfall(self.camera.pos) / 0.004).min(1.0);
        // (it sets in and passes in some seconds)
        let snow = falls * (1.0 + wind.length() / 5.0).min(5.0);
        self.storm.snow += (snow - self.storm.snow) * (dt * 0.6).min(1.0);
        let cover = ((wind.length() - 8.0) / 16.0).max(rain).max(vortex).max(self.storm.snow * 0.7);
        // (a downpour washes earth into the water, a flood brings it along; it
        // takes minutes to settle)
        let floods = nature.floods();
        let silt = if floods > 0.0 { (0.5 + floods / 20.0).min(1.0) } else { ((nature.rain() - 20.0) / 60.0).clamp(0.0, 0.8) };
        let pace = if silt > self.storm.silt { 0.25 } else { 0.012 };
        self.storm.silt += (silt - self.storm.silt) * (dt * pace).min(1.0);
        if self.storm.silt < 0.004 && silt == 0.0 {
            self.storm.silt = 0.0;
        }
        let tremor = (0..6).map(|k| nature.shake(tick + k).length()).fold(0.0, f64::max) as f32 / 4.0;
        let flash = self.storm.flash;
        self.settings.storm = papinvox_render::Storm {
            gale: Vec2::new(wind.x, wind.z),
            rain,
            cover: cover.clamp(0.0, 1.0),
            snow: self.storm.snow,
            flash,
            tremor: tremor.min(1.0),
            silt: self.storm.silt,
        };
        self.storm.flash = if flash < 0.01 { 0.0 } else { flash * (-dt / 0.11).exp() };
        self.effects.weather(&self.sim, self.camera.pos, dt);
        let mut here = vec![];
        self.storm.thunder.retain_mut(|t| {
            t.0 -= dt;
            if t.0 <= 0.0 {
                here.push((t.1, t.2));
            }
            t.0 > 0.0
        });
        for (at, far) in here {
            // (it fills the sky: heard from its side, not from its distance)
            let eye = self.camera.pos;
            let from = eye + (at - eye).normalize_or_zero() * 3.0 * Self::cells_per_metre();
            self.builtin_sound(Sound::Thunder { far }, Some(from), 1.0 - 0.45 * far);
        }
        if !self.show_loads {
            self.storm.gauges.clear();
            return;
        }
        if self.storm.gauges.is_empty() || tick.abs_diff(self.storm.looked) >= 20 {
            let mut all = self.sim.strain.loaded(0.02);
            if all.len() > GAUGES {
                all.select_nth_unstable_by(GAUGES, |a, b| b.usage.total_cmp(&a.usage));
                all.truncate(GAUGES);
            }
            (self.storm.gauges, self.storm.looked) = (all, tick);
        }
        self.effects.gauges(&self.storm.gauges);
    }

    /// The wind about the ears, 0..1.
    pub(super) fn wind_about(&self) -> f32 {
        let nature = &self.sim.nature;
        if nature.still() {
            return 0.0;
        }
        let at = self.camera.pos;
        let air = nature.air(at, self.sim.tick).wind;
        let here = air.length() * (0.35 + 0.65 * self.sim.shelter(at, air));
        ((here - 4.0) / 32.0).clamp(0.0, 1.0)
    }

    /// The rumble of the ground, of what slides and of whirlwinds, 0..1.
    pub(super) fn rumble_about(&self) -> f32 {
        let (nature, tick) = (&self.sim.nature, self.sim.tick);
        if nature.still() {
            return 0.0;
        }
        let far = |at: Vec3| at.distance(self.camera.pos) * VOXEL_M;
        let quake = (0..15).map(|k| nature.shake(tick + k).length()).fold(0.0, f64::max) as f32 / 3.5;
        let whirl = nature.vortices(tick).map(|v| v.speed / 55.0 / (1.0 + (far(v.at) / 45.0).powi(2))).sum::<f32>();
        let slides = nature.sliding().filter_map(|id| self.sim.bodies.binary_search_by_key(&id, |b| b.id).ok());
        let slides =
            slides.map(|i| &self.sim.bodies[i]).map(|b| b.linvel.length() * (b.mass.mass_kg / 600.0).min(2.0) / (1.0 + (far(b.com_world()) / 20.0).powi(2)));
        (quake + whirl + slides.sum::<f32>() / 60.0).clamp(0.0, 1.0)
    }

    /// What the wind and the ground do to somebody who walks: a velocity to
    /// go with their own, cells/s. The updraft of a whirlwind lifts them.
    pub(super) fn buffeted(&mut self, pl: &mut Player, dt: f32) -> Vec3 {
        let ease = if pl.on_ground { 8.0 } else { 3.0 };
        self.storm.footing += (f32::from(u8::from(pl.on_ground)) - self.storm.footing) * (ease * dt).min(1.0);
        let nature = &self.sim.nature;
        if nature.still() {
            self.storm.blown = Vec3::ZERO;
            return Vec3::ZERO;
        }
        let shake = if pl.on_ground { nature.shake(self.sim.tick).as_vec3() } else { Vec3::ZERO };
        let push = self.sim.wind_push(pl.eye()) * if pl.swimming { 0.2 } else { 1.0 };
        pl.vel.y += push.y * dt * Self::cells_per_metre();
        let along = (push - shake).with_y(0.0);
        let blown = &mut self.storm.blown;
        // (the wind also holds up the shoes)
        let grip = if pl.on_ground { (GRIP_MS2 * (1.0 - push.y / papinvox_core::physics::GRAVITY_MS2)).max(0.0) } else { 0.0 };
        if *blown == Vec3::ZERO && along.length() <= grip {
            // leaning into it holds, at the cost of some pace
            return along * 0.14 * Self::cells_per_metre();
        }
        *blown += along * dt;
        *blown -= blown.clamp_length_max(grip * dt);
        if pl.on_ground && blown.length() < 0.02 {
            *blown = Vec3::ZERO;
        }
        // no faster than the wind itself
        *blown = blown.clamp_length_max(35.0);
        *blown * Self::cells_per_metre()
    }

    /// The camera as the shaking ground has it, `alpha` of the way through
    /// the last tick.
    pub(crate) fn shaken_camera(&self, alpha: f32) -> papinvox_render::Camera {
        let mut camera = self.camera.clone();
        if self.player.is_none() || self.storm.footing < 0.01 {
            return camera;
        }
        let sway = self.sim.nature.sway(self.sim.tick as f64 - 1.0 + f64::from(alpha)).as_vec3() * self.storm.footing;
        if sway == Vec3::ZERO {
            return camera;
        }
        // (soft at its end, so that it never comes to a sudden stop)
        let far = sway.length();
        let sway = sway / far * CARRIES_M * (far / CARRIES_M).tanh();
        let way = sway.normalize_or_zero();
        let step = sway.length() * Self::cells_per_metre();
        let free = self.grid.raycast(camera.pos, way, 256).hit().map_or(step, |h| (h.t - 0.12 * Self::cells_per_metre()).clamp(0.0, step));
        camera.pos += way * free;
        let (_, right, _) = camera.basis();
        camera.yaw += sway.dot(right) * 0.09;
        camera.pitch = (camera.pitch + (sway.y + 0.4 * sway.dot(camera.forward())) * 0.09).clamp(-1.55, 1.55);
        camera
    }
}
