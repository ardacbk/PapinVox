//! What nature does to the world: wind and its gusts, whirlwinds,
//! earthquakes, floods, slides, snow and lightning.
//!
//! An [`Event`] comes in as a command like any other
//! ([`crate::sim::Command::Nature`]) and goes on by itself. What it is at a
//! tick follows from what it was asked to be and the tick, so that a replay
//! has the same storm. Units are those of a weather report: metres, metres a
//! second, magnitudes. Places are global cells.
//!
//! This module knows how strong the wind blows and how the ground shakes at a
//! place and a time. What that does to bodies, to what is built
//! ([`crate::strain`]), to water and to fire is in the tick of the
//! simulation.

use crate::rng::{hash2, unit, value_noise3};
use crate::sim::{DT, TICK_HZ};
use crate::VOXEL_M;
use glam::{DVec2, DVec3, IVec3, Vec3};
use std::f64::consts::TAU;

/// Something nature does.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// From now on the wind blows `toward` (m/s, the mean of ten minutes ten
    /// metres over open ground); it gets there within `ramp` seconds. Gusts
    /// are up to two thirds stronger.
    Wind { toward: Vec3, ramp: f32 },
    /// So much rain from now on, millimetres an hour.
    Rain { mm_h: f32 },
    /// A whirlwind touches down at `at` and goes `going` (m/s). Its wind is
    /// strongest, `speed` m/s, `radius` metres from its middle.
    Tornado { at: IVec3, going: Vec3, speed: f32, radius: f32, seconds: f32 },
    /// The ground shakes as `km` kilometres from an earthquake of this
    /// magnitude, most along the angle `along` (radians from x towards z).
    /// The same `seed` shakes it the same way.
    Quake { magnitude: f32, km: f32, along: f32, seed: u32, aftershocks: bool },
    /// Water comes over the line from `a` to `b`: `m3_s` cubic metres a
    /// second for so long.
    Flood { a: IVec3, b: IVec3, m3_s: f32, seconds: f32 },
    /// The slope round `at` lets go, `radius` metres each way and `depth`
    /// deep: the ground, or only the snow on it.
    Slide { at: IVec3, radius: f32, depth: f32, snow: bool },
    /// Snow comes down round `at` until it lies `depth` metres deep where the
    /// wind neither takes nor brings any.
    Snow { at: IVec3, radius: f32, depth: f32, seconds: f32 },
    /// Lightning comes down near `at` and strikes what stands out there.
    Lightning { at: IVec3 },
    /// All of it is over, the wind dies down.
    Calm,
}

impl Event {
    /// Could this happen? (An event of a file or another player is not to
    /// bring in anything that is not a number.)
    pub fn valid(&self) -> bool {
        let within = |v: f32, most: f32| v.is_finite() && (0.0..=most).contains(&v);
        let speed = |v: Vec3, most: f32| v.is_finite() && v.length() <= most;
        match self {
            Event::Wind { toward, ramp } => speed(*toward, 120.0) && within(*ramp, 3600.0),
            Event::Rain { mm_h } => within(*mm_h, 500.0),
            Event::Tornado { going, speed: s, radius, seconds, .. } => {
                speed(*going, 40.0) && within(*s, 150.0) && (1.0..=200.0).contains(radius) && within(*seconds, 3600.0)
            }
            Event::Quake { magnitude, km, along, .. } => (3.0..=9.5).contains(magnitude) && within(*km, 1000.0) && along.is_finite(),
            Event::Flood { m3_s, seconds, a, b } => within(*m3_s, 2000.0) && within(*seconds, 3600.0) && (*b - *a).as_vec3().length() * VOXEL_M <= 400.0,
            Event::Slide { radius, depth, .. } => (1.0..=30.0).contains(radius) && (0.1..=6.0).contains(depth),
            Event::Snow { radius, depth, seconds, .. } => within(*radius, 200.0) && within(*depth, 5.0) && (1.0..=36000.0).contains(seconds),
            Event::Lightning { .. } | Event::Calm => true,
        }
    }

    /// How many seconds it goes on, if it ends by itself.
    fn lasts(&self) -> Option<f64> {
        Some(match self {
            Event::Tornado { seconds, .. } | Event::Flood { seconds, .. } | Event::Snow { seconds, .. } => f64::from(*seconds),
            _ => return None,
        })
    }
}

/// The air at a place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Air {
    /// m/s, as it would be ten metres over open ground.
    pub wind: Vec3,
    /// How much thinner it is than the air around, pascals.
    pub drop: f32,
}

/// A whirlwind as it is now, for whoever draws it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vortex {
    /// Its foot, global cells (the height is that where it touched down).
    pub at: Vec3,
    /// How it goes, m/s.
    pub going: Vec3,
    /// Its strongest wind now, m/s, and how far from its middle, metres.
    pub speed: f32,
    pub radius: f32,
}

/// Lightning that struck in the last tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flash {
    /// From where to where, global cells.
    pub from: Vec3,
    pub at: Vec3,
    /// It found its way into the ground through metal and did no harm.
    pub grounded: bool,
    pub seed: u32,
}

/// The weight of a cubic metre of air, kg.
pub const AIR_KG_M3: f32 = 1.225;
/// How much the wind over open land comes and goes: the standard deviation
/// of its speed to the mean, ten metres up.
const TURBULENCE: f32 = 0.19;
/// The sizes of the gusts, metres, and how much of the unrest is in each.
const EDDIES: [(f32, f32); 3] = [(70.0, 1.9), (19.0, 1.2), (5.0, 0.7)];
/// What stirs on a calm day, m/s. (The grass that is drawn bends that way.)
const BREEZE: Vec3 = Vec3::new(1.55, 0.0, 0.87);
/// Seconds a whirlwind takes to reach the ground, and to rope out.
const TOUCHDOWN_S: f64 = 4.0;
/// The air goes in towards its middle so much slower than round it, and up.
const INFLOW: f32 = 0.5;
const UPDRAFT: f32 = 0.55;
/// Over so much of its radius the updraft gathers speed from the ground: the
/// air that runs in along it turns up in the corner.
const CORNER: f32 = 0.3;

/// The mean wind, on its way from one to another.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Wind {
    pub from: Vec3,
    pub to: Vec3,
    pub since: u64,
    pub ramp: f32,
}

impl Wind {
    fn at(&self, tick: u64) -> Vec3 {
        let t = (tick.saturating_sub(self.since)) as f32 / TICK_HZ as f32;
        let k = if self.ramp > 0.0 { (t / self.ramp).min(1.0) } else { 1.0 };
        self.from.lerp(self.to, k * k * (3.0 - 2.0 * k))
    }
}

/// Something that goes on.
#[derive(Clone, Debug)]
pub(crate) struct Live {
    pub since: u64,
    pub event: Event,
}

impl Live {
    fn seconds(&self, tick: u64) -> f64 {
        tick.saturating_sub(self.since) as f64 * DT
    }
}

/// See the [module's notes](self).
#[derive(Default)]
pub struct Nature {
    pub(crate) wind: Wind,
    /// Millimetres an hour.
    pub(crate) rain: f32,
    pub(crate) live: Vec<Live>,
    /// How far the wind has carried its gusts, metres.
    pub(crate) drift: DVec2,
    /// Bodies of a slide that are not ground again yet.
    pub(crate) flowing: Vec<Clod>,
    /// How the quakes of `live` shake the ground, worked out ahead.
    shakes: Vec<Shake>,
    /// Lightning of the last tick.
    pub flashes: Vec<Flash>,
}

/// A body of earth or snow that slid.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Clod {
    pub id: u64,
    /// The tick until which it flows.
    pub until: u64,
    /// How often it was found at rest on others that are still bodies.
    pub tries: u32,
}

impl Nature {
    /// Is there nothing to reckon with?
    pub fn still(&self) -> bool {
        self.live.is_empty() && self.flowing.is_empty() && self.wind.to == Vec3::ZERO && self.wind.from == Vec3::ZERO
    }

    /// What goes on by itself starts now.
    pub(crate) fn begin(&mut self, event: Event, tick: u64) {
        match event {
            Event::Wind { toward, ramp } => self.wind = Wind { from: self.wind.at(tick), to: toward.with_y(0.0), since: tick, ramp },
            Event::Rain { mm_h } => self.rain = mm_h,
            Event::Calm => {
                self.live.clear();
                self.shakes.clear();
                // (what slid comes to rest all the same)
                self.flowing.iter_mut().for_each(|f| f.until = f.until.min(tick));
                self.rain = 0.0;
                self.wind = Wind { from: self.wind.at(tick), to: Vec3::ZERO, since: tick, ramp: 3.0 };
            }
            Event::Lightning { .. } => {}
            _ => {
                self.live.push(Live { since: tick, event });
                self.learn();
            }
        }
    }

    /// Work out the shaking ahead for quakes that it is not known of.
    pub(crate) fn learn(&mut self) {
        self.shakes.clear();
        for l in &self.live {
            if let Event::Quake { magnitude, km, along, seed, aftershocks } = l.event {
                self.shakes.push(Shake::new(l.since, 0.0, magnitude, km, along, seed));
                let after = if aftershocks { 3 } else { 0 };
                let mut at = self.shakes.last().expect("it was just put there").ends();
                for k in 0..after {
                    // (Båth: the largest aftershock is 1.2 weaker)
                    let h = hash2(seed, k, 0xAF7);
                    at += 5.0 + 9.0 * f64::from(unit(h));
                    let shake = Shake::new(l.since, at, (magnitude - 1.2 - 0.4 * k as f32).max(3.0), km, along + unit(h ^ 0x77), h);
                    at = shake.ends();
                    self.shakes.push(shake);
                }
            }
        }
    }

    /// A tick has gone by.
    pub(crate) fn pass(&mut self, tick: u64) {
        let u = self.wind.at(tick);
        if u == Vec3::ZERO && tick > self.wind.since {
            (self.wind.from, self.drift) = (self.wind.to, DVec2::ZERO);
        }
        self.drift += DVec2::new(u.x.into(), u.z.into()) * DT;
        let shakes = &self.shakes;
        let over = |l: &Live| match l.event {
            Event::Quake { .. } => shakes.iter().filter(|s| s.since == l.since).all(|s| s.ends() < l.seconds(tick)),
            // (it is done with at once; see `sim`)
            Event::Slide { .. } => false,
            _ => l.event.lasts().is_none_or(|s| s < l.seconds(tick)),
        };
        if self.live.iter().any(over) {
            let gone: Vec<bool> = self.live.iter().map(over).collect();
            let mut k = gone.iter();
            self.live.retain(|_| !k.next().expect("one each"));
            self.learn();
        }
    }

    pub(crate) fn digest(&self) -> u64 {
        if self.still() && self.rain == 0.0 {
            return 0;
        }
        let mut h = u64::from(self.rain.to_bits()) ^ self.wind.since;
        for v in [self.wind.from, self.wind.to] {
            h = h.rotate_left(9) ^ u64::from(v.x.to_bits()) << 32 ^ u64::from(v.z.to_bits());
        }
        h = h.rotate_left(9) ^ self.drift.x.to_bits() ^ self.drift.y.to_bits().rotate_left(7);
        for l in &self.live {
            h = h.rotate_left(13) ^ l.since.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        self.flowing.iter().fold(h, |h, f| h.rotate_left(5) ^ f.id ^ f.until << 32 ^ u64::from(f.tries) << 24)
    }

    /// The mean wind, m/s, ten metres up.
    pub fn mean_wind(&self, tick: u64) -> Vec3 {
        self.wind.at(tick)
    }

    /// Millimetres of rain an hour.
    pub fn rain(&self) -> f32 {
        self.rain
    }

    /// Does the wind get strong enough at `at` within the next seconds to do
    /// anything to what is built?
    pub(crate) fn threatens(&self, at: Vec3, tick: u64) -> bool {
        let mean = self.wind.at(tick).length().max(self.wind.to.length());
        crate::strain::blows(mean * 1.7) || self.vortices(tick).any(|v| ((at - v.at) * VOXEL_M).with_y(0.0).length() < 60.0 + 8.0 * v.radius)
    }

    /// The whirlwinds there are.
    pub fn vortices(&self, tick: u64) -> impl Iterator<Item = Vortex> + '_ {
        self.live.iter().filter_map(move |l| {
            let Event::Tornado { at, going, speed, radius, seconds } = l.event else { return None };
            let t = l.seconds(tick);
            let k = (t / TOUCHDOWN_S).min((f64::from(seconds) - t) / TOUCHDOWN_S).clamp(0.0, 1.0) as f32;
            // it wanders a little beside its way
            let (a, b) = ((0.37 * t) as f32, (0.23 * t) as f32);
            let wander = Vec3::new(a.sin(), 0.0, b.cos() - 1.0) * radius * 0.8;
            let gone = going.with_y(0.0) * t as f32 + wander;
            Some(Vortex { at: at.as_vec3() + gone / VOXEL_M, going, speed: speed * k, radius })
        })
    }

    /// The air at `at` (global cells) now.
    pub fn air(&self, at: Vec3, tick: u64) -> Air {
        let mean = self.wind.at(tick);
        let mut out = Air { wind: self.gust(at, mean), drop: 0.0 };
        for v in self.vortices(tick) {
            v.stir(at, &mut out);
        }
        out
    }

    /// The air at `at` as light things feel it, m/s: the wind, and on a calm
    /// day the breeze that stirs leaves and cloth but nothing else.
    pub fn breeze(&self, at: Vec3, tick: u64) -> Vec3 {
        let wind = self.air(at, tick).wind;
        let calm = (1.0 - self.wind.at(tick).length() / BREEZE.length()).clamp(0.0, 1.0);
        if calm == 0.0 {
            return wind;
        }
        // puffs of it go by, a few metres across
        let t = tick as f32 * crate::sim::DT as f32;
        let p = at * VOXEL_M - BREEZE * t;
        let puff = |size: f32, salt: u32| value_noise3(salt, p.x / size, p.y / size + t * 0.11, p.z / size) * 2.0 - 1.0;
        let (along, across) = (0.75 * puff(9.0, 0xB2EE) + 0.45 * puff(2.3, 0x2E), 0.6 * puff(5.0, 0x51DE));
        wind + (BREEZE * (1.0 + along).max(0.1) + Vec3::new(-BREEZE.z, 0.0, BREEZE.x) * across) * calm
    }

    /// The gusts are blown along with the wind as they are.
    fn gust(&self, at: Vec3, mean: Vec3) -> Vec3 {
        let u = mean.length();
        if u < 0.3 {
            return mean;
        }
        let p = (at * VOXEL_M).as_dvec3() - DVec3::new(self.drift.x, 0.0, self.drift.y);
        let unrest = |salt: u32| {
            let eddy = |&(size, part): &(f32, f32)| {
                let q = (p / f64::from(size)).as_vec3();
                part * (value_noise3(0x6057 ^ salt ^ size as u32, q.x, q.y, q.z) * 2.0 - 1.0)
            };
            EDDIES.iter().map(eddy).sum::<f32>()
        };
        let (along, across) = (unrest(0), unrest(0x51DE));
        let side = Vec3::new(-mean.z, 0.0, mean.x);
        mean * (1.0 + TURBULENCE * along).max(0.15) + side * (0.7 * TURBULENCE * across)
    }

    /// How fast the snow gets deeper at `at` (global cells), metres a second.
    pub fn snowfall(&self, at: Vec3) -> f32 {
        let falls = |e: &Event| match *e {
            Event::Snow { at: mid, radius, depth, seconds } if ((at - mid.as_vec3()) * VOXEL_M).with_y(0.0).length() < radius + 10.0 => depth / seconds,
            _ => 0.0,
        };
        self.live.iter().map(|l| falls(&l.event)).fold(0.0, f32::max)
    }

    /// Cubic metres a second that floods bring in.
    pub fn floods(&self) -> f32 {
        self.live.iter().map(|l| if let Event::Flood { m3_s, .. } = l.event { m3_s } else { 0.0 }).sum()
    }

    /// The bodies that slides are made of.
    pub fn sliding(&self) -> impl Iterator<Item = u64> + '_ {
        self.flowing.iter().map(|f| f.id)
    }

    /// How the ground speeds up now, m/s².
    pub fn shake(&self, tick: u64) -> DVec3 {
        self.shakes.iter().map(|s| s.pull(tick as f64 * DT)).sum()
    }

    /// How far it has been carried from its place, metres, for a camera that
    /// stands on it; `tick` may lie between two.
    pub fn sway(&self, tick: f64) -> DVec3 {
        self.shakes.iter().map(|s| s.carry(tick * DT)).sum()
    }

    /// The largest acceleration a quake that goes on has, m/s².
    pub fn quake_peak(&self) -> f64 {
        self.shakes.iter().map(|s| s.peak).fold(0.0, f64::max)
    }
}

impl Vortex {
    /// What it does to the air at `at` (after Vatistas: about still in the
    /// middle, strongest at its radius, dying away outside).
    pub fn stir(&self, at: Vec3, air: &mut Air) {
        let d = (at - self.at) * VOXEL_M;
        let (flat, height) = (d.with_y(0.0), d.y.max(0.0));
        // it leans and widens as it goes up
        let core = self.radius * (1.0 + height / 60.0);
        let r = flat.length();
        let q = r / core;
        if q > 40.0 {
            return;
        }
        let q4 = q.powi(4);
        let round = self.speed * q * std::f32::consts::SQRT_2 / (1.0 + q4).sqrt();
        let out = if r > 1e-3 { flat / r } else { Vec3::X };
        let way = Vec3::new(-out.z, 0.0, out.x);
        let near = (-height / 25.0).exp();
        let up = self.speed * UPDRAFT * (-0.5 * q * q).exp() * (0.25 + 0.75 * (height / (CORNER * self.radius)).min(1.0));
        air.wind +=
            way * round - out * (round * INFLOW * near) + Vec3::Y * up + self.going.with_y(0.0) * (self.speed / (self.speed + 1.0)) / (1.0 + 0.25 * q * q);
        air.drop += AIR_KG_M3 * self.speed * self.speed * (std::f32::consts::FRAC_PI_2 - (q * q).atan());
    }
}

/// The waves of an earthquake at a place, as a sum of swings: strong and
/// quick ones near a small one, long ones far from a big one.
struct Shake {
    since: u64,
    /// Seconds after that at which it begins here.
    at: f64,
    /// Seconds after which the second, sideways waves come in.
    later: f64,
    /// How long it shakes hard.
    lasts: f64,
    /// Along x, y and z: the pace (radians a second), the phase, m/s².
    swings: [[(f64, f64, f64); SWINGS]; 3],
    /// Its largest acceleration, m/s².
    peak: f64,
}

const SWINGS: usize = 16;
/// The slowest and quickest swings, hertz.
const PACES: (f64, f64) = (0.35, 14.0);
/// Soft ground answers most to this many hertz, and as if damped so much.
const GROUND_HZ: f64 = 2.4;
const GROUND_DAMPS: f64 = 0.6;
/// The first waves are so much weaker than those that come after.
const FIRST: f64 = 0.22;

impl Shake {
    fn new(since: u64, at: f64, magnitude: f32, km: f32, along: f32, seed: u32) -> Self {
        let (m, km) = (f64::from(magnitude), f64::from(km));
        // Joyner and Boore (1981): the peak on firm ground, in g
        let r = km.hypot(7.3);
        let peak = 9.81 * 10f64.powf(-1.02 + 0.249 * m - r.log10() - 0.00255 * r);
        // Brune: a big one has more of the slow swings
        let corner = 1.715e7 * (100.0 / 10f64.powf(1.5 * m + 16.05)).cbrt();
        let strength = |hz: f64| {
            let source = hz * hz / (1.0 + (hz / corner).powi(2));
            let q = hz / GROUND_HZ;
            let ground = ((1.0 + (2.0 * GROUND_DAMPS * q).powi(2)) / ((1.0 - q * q).powi(2) + (2.0 * GROUND_DAMPS * q).powi(2))).sqrt();
            source * ground * (-std::f64::consts::PI * 0.045 * hz).exp() * hz.sqrt()
        };
        let mut swings = [[(0.0, 0.0, 0.0); SWINGS]; 3];
        for (axis, set) in swings.iter_mut().enumerate() {
            for (i, s) in set.iter_mut().enumerate() {
                let h = hash2(seed, i as i32, axis as i32 + 0x5E15);
                let share = (i as f64 + f64::from(unit(h))) / SWINGS as f64;
                let hz = PACES.0 * (PACES.1 / PACES.0).powf(share) * if axis == 1 { 1.5 } else { 1.0 };
                *s = (hz * TAU, f64::from(unit(h.wrapping_mul(0x9E37_79B1))) * TAU, strength(hz));
            }
        }
        let mut out = Self { since, at, later: 0.6 + r / 9.0, lasts: 10f64.powf(0.3 * m - 1.2).max(1.0), swings, peak };
        // as strong as it is to be, whatever the swings make of each other
        let steps = (out.ends_after() * f64::from(TICK_HZ)) as usize;
        let (along, across) = (f64::from(along).cos().abs().max(0.25), f64::from(along).sin().abs().max(0.25));
        let wanted = [along, 0.62, across].map(|k| k * peak);
        for (axis, wanted) in wanted.into_iter().enumerate() {
            let most = (0..=steps).map(|i| out.pull_after(i as f64 * DT)[axis].abs()).fold(0.0, f64::max);
            out.swings[axis].iter_mut().for_each(|s| s.2 *= wanted / most.max(1e-12));
        }
        out
    }

    /// Seconds from the event to its end.
    fn ends(&self) -> f64 {
        self.at + self.ends_after()
    }

    fn ends_after(&self) -> f64 {
        self.later + 3.2 * self.lasts + 2.0
    }

    /// How strong it is, `t` seconds after it began here: a part of all, for
    /// what goes sideways and for up and down.
    fn envelope(&self, t: f64) -> (f64, f64) {
        if t <= 0.0 || t >= self.ends_after() {
            return (0.0, 0.0);
        }
        let first = FIRST * (t / 0.25).min(1.0);
        let s = t - self.later;
        let main = if s <= 0.0 {
            0.0
        } else {
            let rise = 0.12 * self.lasts + 0.2;
            let fall = (s - rise - 0.75 * self.lasts).max(0.0);
            (s / rise).min(1.0).powi(2) * (-2.2 * fall / self.lasts).exp()
        };
        let end = ((self.ends_after() - t) / 1.5).min(1.0);
        (main.max(0.35 * first) * end, main.max(first) * end)
    }

    fn sum(&self, t: f64, of: impl Fn(f64, f64, f64) -> f64) -> DVec3 {
        let (side, up) = self.envelope(t);
        let axis = |k: usize| self.swings[k].iter().map(|&(w, p, a)| of(w, p, a)).sum::<f64>() * if k == 1 { up } else { side };
        DVec3::new(axis(0), axis(1), axis(2))
    }

    fn pull_after(&self, t: f64) -> DVec3 {
        self.sum(t, |w, p, a| a * (w * t + p).sin())
    }

    /// The acceleration at `now`, seconds of the simulation.
    fn pull(&self, now: f64) -> DVec3 {
        self.pull_after(now - self.since as f64 * DT - self.at)
    }

    /// And how far it has carried the ground, metres. (Swings slower than a
    /// second are felt more than seen.)
    fn carry(&self, now: f64) -> DVec3 {
        let t = now - self.since as f64 * DT - self.at;
        self.sum(t, |w, p, a| -a / (w * w + 4.0) * (w * t + p).sin())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cells(m: Vec3) -> Vec3 {
        m / VOXEL_M
    }

    /// Over ten minutes the wind is what the report says; gusts reach half as
    /// much again and more, but not twice as much.
    #[test]
    fn gusts_come_and_go_round_the_mean() {
        let mut n = Nature::default();
        n.begin(Event::Wind { toward: Vec3::new(25.0, 0.0, 0.0), ramp: 0.0 }, 0);
        let (mut sum, mut square, mut most) = (0.0, 0.0, 0.0_f32);
        let ticks = 36_000;
        for t in 1..=ticks {
            n.pass(t);
            let u = n.air(cells(Vec3::new(40.0, 10.0, 7.0)), t).wind.x;
            sum += u;
            square += u * u;
            most = most.max(u);
        }
        let mean = sum / ticks as f32;
        let unrest = (square / ticks as f32 - mean * mean).sqrt() / mean;
        assert!((mean - 25.0).abs() < 2.0, "mean {mean}");
        assert!((0.1..0.3).contains(&unrest), "turbulence {unrest}");
        assert!((35.0..50.0).contains(&most), "gust {most}");
    }

    #[test]
    fn a_whirlwind_blows_round_its_middle_and_goes_on() {
        let mut n = Nature::default();
        n.begin(Event::Tornado { at: IVec3::ZERO, going: Vec3::new(5.0, 0.0, 0.0), speed: 60.0, radius: 10.0, seconds: 60.0 }, 0);
        let t = 20 * u64::from(TICK_HZ);
        let v = n.vortices(t).next().unwrap();
        assert!((v.at.x * VOXEL_M - 100.0).abs() < 10.0 && v.speed == 60.0, "{v:?}");
        let at = |m: Vec3| n.air(v.at + cells(m), t);
        let edge = at(Vec3::new(0.0, 2.0, 10.0));
        assert!((55.0..75.0).contains(&edge.wind.with_y(0.0).length()), "{edge:?}");
        // it is lifted most in the middle, where the air is thin
        let middle = at(Vec3::new(0.0, 6.0, 0.0));
        assert!(middle.wind.y > 25.0 && middle.drop > 6000.0 && middle.drop < 8000.0, "{middle:?}");
        assert!(at(Vec3::new(100.0, 2.0, 0.0)).wind.length() < 15.0);
        // and in the end it is gone
        for t in 0..=61 * u64::from(TICK_HZ) {
            n.pass(t);
        }
        assert!(n.live.is_empty());
    }

    /// The peak is that of the law of attenuation; the slow swings grow with
    /// the magnitude; it begins with the weak waves and ends.
    #[test]
    fn a_quake_is_as_strong_as_its_magnitude() {
        let shake = |m: f32, km: f32| Shake::new(0, 0.0, m, km, 0.0, 7);
        let most = |s: &Shake, a: usize| (0..6000).map(|i| s.pull_after(f64::from(i) * DT)[a].abs()).fold(0.0, f64::max);
        let (five, seven) = (shake(5.0, 10.0), shake(7.0, 10.0));
        assert!((most(&seven, 0) / 9.81 - 0.40).abs() < 0.02, "{}", most(&seven, 0) / 9.81);
        assert!((most(&five, 0) / 9.81 - 0.126).abs() < 0.01);
        assert!(most(&shake(7.0, 80.0), 0) < 0.2 * most(&seven, 0));
        assert!(most(&seven, 1) < 0.65 * most(&seven, 0));
        let carried = |s: &Shake| (0..6000).map(|i| s.carry(f64::from(i) * DT).x.abs()).fold(0.0, f64::max);
        assert!(carried(&seven) > 4.0 * carried(&five) && carried(&seven) < 0.6, "{} {}", carried(&seven), carried(&five));
        let early = (0..60).map(|i| seven.pull_after(f64::from(i) * DT).x.abs()).fold(0.0, f64::max);
        assert!(early > 0.0 && early < 0.3 * most(&seven, 0));
        assert_eq!(seven.pull_after(seven.ends_after() + 0.1), DVec3::ZERO);
    }

    #[test]
    fn nonsense_is_not_an_event() {
        assert!(!Event::Wind { toward: Vec3::splat(f32::NAN), ramp: 1.0 }.valid());
        assert!(!Event::Quake { magnitude: 12.0, km: 1.0, along: 0.0, seed: 0, aftershocks: false }.valid());
        assert!(!Event::Flood { a: IVec3::ZERO, b: IVec3::X, m3_s: f32::INFINITY, seconds: 1.0 }.valid());
        assert!(Event::Calm.valid());
    }
}
