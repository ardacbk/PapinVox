//! Visual effects, for the eye only: spray, foam, bubbles, debris, motes
//! and rain.
//! The particles themselves live and move on the GPU (papinvox-render); this
//! side only decides, from the simulation, where new ones appear: a short
//! list of emitters per frame. Nothing here is fed back into the simulation,
//! so effects are not part of the state, the digest or checkpoints.

use crate::body::cell_m;
use crate::material::{blocks_ray, ids};
use crate::rng::Rng;
use crate::sim::Sim;
use crate::world::{EditShape, MaterialId, World};
use glam::{IVec3, Vec2, Vec3};

/// Ripple impacts handed to the renderer per update.
pub const MAX_IMPACTS: usize = 64;
/// New particles per frame at most (the GPU emit pass is sized for it).
pub const MAX_NEW_PER_FRAME: u32 = 16_384;
/// Raindrops per second in a downpour.
const RAIN_PER_S: f32 = 24_000.0;
/// Rain rings on the water per second in a downpour.
const RAIN_RINGS_PER_S: f32 = 900.0;
/// A splashing body throws at most this many spray particles.
const MAX_SPLASH: u32 = 400;
/// Flames this near the eye throw sparks and smoke, metres, and the most
/// flames that do, the nearest ones.
const FIRE_RANGE_M: f32 = 32.0;
const MAX_FIRES: usize = 96;

/// What a particle does; the GPU update pass implements each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    /// Flies ballistically; back in the water some of it turns to foam.
    Spray = 0,
    /// Floats on the surface and drifts; falls when the water runs out.
    Foam = 1,
    /// Rises through water with a wobble and pops at the surface.
    Bubble = 2,
    /// A chip of material: falls, bounces, settles, sinks slowly in water.
    Debris = 3,
    /// Hangs in the air and drifts slowly (dust, benchmarks).
    Mote = 4,
    /// A raindrop: falls straight, drawn as a streak; gone on the ground or
    /// in the water.
    Rain = 5,
    /// A leaf from a nearby canopy, drifting down until it fades away.
    Leaf = 6,
    /// Surface cells moved by the earth tool, with a fixed travel time.
    Bank = 7,
    /// A wind-blown flake. Snow cover is shaded separately from the particles.
    Snow = 8,
    /// A glowing fleck off a fire: shoots up, swirls and burns out.
    Spark = 9,
    /// A puff of smoke: rises, swelling a little, and thins away.
    Smoke = 10,
    /// Water vapour from an extinguished source.
    Steam = 11,
    /// A strip of cubes on an airborne water parcel's actual arc. Rebuilt
    /// each frame. `pos` and `vel` describe the leading edge and `life.0`
    /// gives the time between samples, going backwards along the arc.
    Parcel = 12,
}

/// A burst of `count` new particles. Each starts at a random point of the
/// box `pos ± spread` with velocity `vel`, plus a random direction times
/// `jitter`, plus `ring` outwards from `pos` (horizontally), plus up to `up`
/// upwards. Units: global cells and cells per second.
#[derive(Clone, Copy, Debug)]
pub struct Emitter {
    pub pos: Vec3,
    pub spread: Vec3,
    pub vel: Vec3,
    pub jitter: f32,
    pub ring: f32,
    pub up: f32,
    pub count: u32,
    pub kind: Kind,
    /// Cube edge in cells (snapped to a grid of that size for the voxel look).
    pub size: u32,
    /// Material whose colour debris takes (ignored by the other kinds).
    pub material: MaterialId,
    /// Seconds: each particle lives a random time in this range.
    pub life: (f32, f32),
}

impl Emitter {
    fn new(kind: Kind, pos: Vec3, count: u32) -> Self {
        Emitter { pos, spread: Vec3::ZERO, vel: Vec3::ZERO, jitter: 0.0, ring: 0.0, up: 0.0, count, kind, size: 1, material: 0, life: (1.0, 2.0) }
    }
}

#[derive(Clone, Debug, Default)]
pub struct EffectStats {
    /// Particles requested since the start.
    pub emitted: u64,
    pub emitters_last: usize,
    pub update_us_last: u64,
    pub update_us_max: u64,
}

pub struct Effects {
    /// This frame's new particles, in emission order (at most
    /// [`MAX_NEW_PER_FRAME`] in all).
    pub emitters: Vec<Emitter>,
    /// Surface ripple impacts of the last update, for the renderer: x, z
    /// (global cells), radius (cells), strength (pushes the surface down).
    /// Large ones first, at most [`MAX_IMPACTS`].
    pub impacts: Vec<[f32; 4]>,
    /// Bodies that hit the water in the last update, for sounds: where on
    /// the surface (global cells) and how hard, 0..1.
    pub splashes: Vec<(Vec3, f32)>,
    small: Vec<[f32; 4]>,
    pub stats: EffectStats,
    rng: Rng,
    last_step: u64,
    /// Body id → submerged fraction at the last update.
    wet: Vec<(u64, f32)>,
    /// Earlier surface impacts have already made their rings.
    seen_tick: u64,
    /// Particles requested this frame.
    budget_used: u32,
    /// Crumbs up to this serial have had their chips thrown.
    crumb_seen: u64,
    // Support jobs may finish a few ticks after a quiet sculpt stroke.
    quiet_soil: Vec<(u64, Vec3, f32)>,
}

impl Default for Effects {
    fn default() -> Self {
        Self::new()
    }
}

/// 10 cm in cells.
fn dm() -> f32 {
    crate::res() as f32
}

/// The usual drop and foam sizes: 2.5-5 cm, never under one cell.
fn small_size() -> u32 {
    (crate::res() / 4).max(1) as u32
}

fn big_size() -> u32 {
    (crate::res() / 2).max(1) as u32
}

impl Effects {
    /// Carry the skin of the cut in low arcs towards the bank that
    /// actually received it. Sample columns, not the volume of the edit.
    /// Every strip stays within the frame budget even on a 1.25 cm grid.
    pub fn earth(&mut self, changes: &crate::world::ChangeSet, at: IVec3, radius: i32) {
        const SECTORS: usize = 48;
        let r = radius.clamp(1, 10 * crate::res());
        let reach = r + (2 * r / 3).max(1);
        let step = ((reach + 23) / 24).max(1);
        let span = reach / step;
        let side = 2 * span + 1;
        let mut samples = vec![None; (side * side) as usize];
        for run in &changes.runs {
            let d = run.start - at;
            if d.z.abs() > reach || d.z % step != 0 {
                continue;
            }
            let from = run.new == crate::world::AIR;
            let m = if from { run.old } else { run.new };
            if !crate::field::terrain(m) {
                continue;
            }
            let first = d.x + (-d.x).rem_euclid(step);
            for x in (first..d.x + run.len as i32).step_by(step as usize) {
                if x.abs() > reach {
                    continue;
                }
                let i = ((d.z / step + span) * side + x / step + span) as usize;
                let p = at + IVec3::new(x, d.y, d.z);
                if samples[i].is_none_or(|(q, _, _): (IVec3, _, _)| q.y < p.y) {
                    samples[i] = Some((p, from, m));
                }
            }
        }
        let sector = |p: IVec3| {
            let d = (p - at).as_vec3();
            ((d.z.atan2(d.x) / std::f32::consts::TAU + 1.0) * SECTORS as f32) as usize % SECTORS
        };
        let mut bank = [(Vec3::ZERO, 0); SECTORS];
        let mut centre = Vec3::ZERO;
        let mut n = 0;
        for &(p, from, _) in samples.iter().flatten() {
            if !from {
                let offset = (p - at).as_vec3();
                let (sum, count) = &mut bank[sector(p)];
                *sum += offset;
                *count += 1;
                centre += offset;
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        centre /= n as f32;
        for (p, from, m) in samples.into_iter().flatten() {
            if !from {
                continue;
            }
            let (sum, count) = bank[sector(p)];
            let end = if count > 0 { sum / count as f32 } else { centre };
            let travel = end - (p - at).as_vec3();
            let edge = step as f32;
            self.emit(Emitter {
                pos: p.as_vec3() + Vec3::splat(0.5),
                spread: Vec3::splat(edge * 0.08),
                vel: travel / 0.36,
                jitter: 0.2 * edge,
                ring: 0.0,
                up: 0.0,
                count: 1,
                kind: Kind::Bank,
                size: step as u32,
                material: m,
                life: (0.36, 0.36),
            });
        }
    }

    /// A paddle blade enters a wet column. Use one short pressure dip
    /// and a matching crest at the blade's trailing edge.
    pub fn paddle(&mut self, lip: Vec3, wake: Vec3) {
        let radius = 1.55 * dm();
        let tail = lip + wake * radius;
        self.ripple(lip.x, lip.z, radius, 0.19);
        self.ripple(tail.x, tail.z, radius, -0.19);
        self.emit(Emitter {
            spread: Vec3::splat(radius * 0.6),
            vel: wake * dm() * 8.0,
            up: 10.0 * dm(),
            jitter: 5.5 * dm(),
            life: (0.15, 0.52),
            size: small_size(),
            ..Emitter::new(Kind::Spray, lip, 7)
        });
        self.emit(Emitter {
            spread: Vec3::splat(radius * 0.5),
            vel: wake * dm() * 3.1,
            life: (0.45, 1.12),
            size: small_size(),
            ..Emitter::new(Kind::Foam, tail, 9)
        });
    }

    /// The rim and aerated centre follow the actual transfer volume.
    pub fn pump(&mut self, at: Vec3, drain: bool, litres: f32) {
        let scale = (litres / 1024.0).cbrt().clamp(0.1, 1.0);
        let r = scale / cell_m();
        let n = (scale * 300.0) as u32;
        self.splashes.push((at, scale * 0.7));
        self.ripple(at.x, at.z, 0.5 * r, if drain { -0.22 } else { 0.28 } * scale);
        let rim = Vec3::new(0.46, 0.0, 0.46) * r;
        self.emit(Emitter { spread: rim, ring: if drain { -r } else { r }, life: (0.5, 1.3), size: small_size(), ..Emitter::new(Kind::Foam, at, n / 2) });
        if !drain {
            self.emit(Emitter {
                spread: rim,
                ring: 1.7 * r,
                jitter: 0.8 * r,
                up: 3.5 * r,
                life: (0.45, 1.1),
                size: small_size(),
                ..Emitter::new(Kind::Spray, at + Vec3::Y * 0.35 * r, n)
            });
            self.emit(Emitter { spread: rim, jitter: 0.3 * r, life: (0.8, 1.6), size: small_size(), ..Emitter::new(Kind::Bubble, at, n / 3) });
        }
    }

    pub fn new() -> Self {
        Self {
            emitters: Vec::new(),
            impacts: Vec::new(),
            splashes: Vec::new(),
            small: Vec::new(),
            stats: EffectStats::default(),
            rng: Rng::new(0x5EA_5BA7),
            last_step: 0,
            wet: Vec::new(),
            seen_tick: 0,

            budget_used: 0,
            crumb_seen: 0,
            quiet_soil: Vec::new(),
        }
    }

    /// Queue an emitter, trimmed to what is left of this frame's budget.
    pub fn emit(&mut self, mut e: Emitter) {
        let left = MAX_NEW_PER_FRAME - self.budget_used;
        e.count = e.count.min(left);
        if e.count == 0 {
            return;
        }
        self.budget_used += e.count;
        self.stats.emitted += e.count as u64;
        self.emitters.push(e);
    }

    /// A small ripple impact; beyond the cap a random earlier one is replaced.
    fn ripple(&mut self, x: f32, z: f32, radius: f32, strength: f32) {
        let i = [x, z, radius, strength];
        if self.small.len() < MAX_IMPACTS {
            self.small.push(i);
        } else {
            let k = (self.rng.next_u32() as usize) % self.small.len();
            self.small[k] = i;
        }
    }

    /// Rain around `eye` (global cells) for a frame of `dt` seconds:
    /// `amount` 0..1 (a drizzle to a downpour), blown by `wind` (metres per
    /// second, x and z). Drops fill a box around the eye, denser near it, and
    /// ring the water there. The renderer's `FrameSettings::rain` darkens the
    /// sky and wets the ground to match.
    pub fn rain(&mut self, eye: Vec3, amount: f32, wind: Vec2, dt: f32) {
        let amount = amount.clamp(0.0, 1.0);
        if amount <= 0.0 || dt <= 0.0 {
            return;
        }
        let m = 1.0 / cell_m(); // cells per metre
        let fall = 9.0 * m;
        let blow = Vec3::new(wind.x, 0.0, wind.y) * m;
        // (radius, height above the eye, height below, share of the drops)
        for (r, above, below, share) in [(7.0, 9.0, 3.0, 0.45), (22.0, 16.0, 6.0, 0.55)] {
            let (r, above, below) = (r * m, above * m, below * m);
            let n = self.count(RAIN_PER_S * amount * share * dt);
            // a drop is in the air (above + below) / fall seconds at most
            let life = (above + below) / fall;
            // upwind, so the drops blow in over the eye
            let pos = eye + Vec3::new(0.0, (above - below) * 0.5, 0.0) - blow * life * 0.5;
            self.emit(Emitter {
                spread: Vec3::new(r, (above + below) * 0.5, r),
                vel: Vec3::new(blow.x, -fall, blow.z),
                jitter: 0.3 * m,
                life: (life * 0.3, life),
                ..Emitter::new(Kind::Rain, pos, n)
            });
        }
        // rings on the water nearby
        let rings = self.count(RAIN_RINGS_PER_S * amount * dt);
        for _ in 0..rings {
            let a = self.rng.f32() * std::f32::consts::TAU;
            let d = self.rng.f32().sqrt() * 12.0 * m;
            self.ripple(eye.x + a.cos() * d, eye.z + a.sin() * d, 0.6 * dm(), 0.006);
        }
    }

    /// Shed a few leaves from the exposed underside of nearby foliage.
    /// Sampling upward from eye level keeps the work independent of tree size.
    pub fn falling_leaves(&mut self, grid: &crate::raycast::GpuGrid, eye: Vec3, wind: Vec2, sway: f32, dt: f32) {
        if dt <= 0.0 || sway <= 0.0 || wind.length_squared() < 0.01 {
            return;
        }
        let m = 1.0 / cell_m();
        let attempts = self.count(36.0 * sway.min(1.0) * dt.min(0.1));
        let drift = wind.clamp_length_max(8.0) * 0.12;
        for _ in 0..attempts {
            let offset = Vec3::new(self.rng.f32() - 0.5, 0.0, self.rng.f32() - 0.5) * (20.0 * m);
            let from = eye + offset;
            let Some(hit) = grid.raycast(from, Vec3::Y, 512).hit() else { continue };
            if hit.normal != IVec3::NEG_Y || hit.t > 12.0 * m || !crate::material::is_foliage(hit.material) {
                continue;
            }
            let pos = from + Vec3::Y * (hit.t - 0.6);
            self.emit(Emitter {
                material: hit.material,
                vel: Vec3::new(drift.x, -0.45, drift.y) * m,
                size: big_size(),
                // long enough to reach the ground from a low crown
                life: (3.0, 7.0),
                ..Emitter::new(Kind::Leaf, pos, 1)
            });
        }
        // pollen and seed fluff hanging in the air round the eye, drifting
        // with the wind (lit by the sun, it glints in the light shafts)
        let pollen = self.count(30.0 * sway.min(1.0) * dt.min(0.1));
        if pollen > 0 {
            self.emit(Emitter {
                material: crate::material::ids::FLOWER_YELLOW,
                spread: Vec3::new(9.0, 1.6, 9.0) * m,
                vel: Vec3::new(drift.x, 0.0, drift.y) * 0.5 * m,
                jitter: 0.06 * m,
                size: small_size(),
                life: (4.0, 9.0),
                ..Emitter::new(Kind::Mote, eye - Vec3::Y * 0.2 * m, pollen)
            });
        }
    }

    /// A short burst of steam at each wet face. Escape through the air
    /// adjacent to a wick or up the contiguous water column.
    pub fn quench(&mut self, world: &World, contacts: &[Vec3]) {
        let cpm = 1. / cell_m();
        for &p in contacts {
            let base = p.floor().as_ivec3();
            let mut at = None;
            for dir in [IVec3::Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z, IVec3::NEG_Y, IVec3::ZERO] {
                let mut c = base + dir;
                let mut m = world.material(c);
                if m == ids::WATER {
                    for _ in 0..(4 * crate::res()) {
                        c += IVec3::Y;
                        m = world.material(c);
                        if m != ids::WATER {
                            break;
                        }
                    }
                }
                if m == ids::AIR {
                    at = Some(c.as_vec3() + 0.5);
                    break;
                }
            }
            if let Some(origin) = at {
                self.emit(Emitter {
                    spread: Vec3::splat(0.42),
                    vel: Vec3::Y * cpm * 1.2,
                    jitter: 0.34 * cpm,
                    size: small_size(),
                    life: (0.36, 1.18),
                    ..Emitter::new(Kind::Steam, origin, 12)
                });
            }
        }
    }

    /// Sparks and smoke off the `flames` (global cells) near `eye`, for a
    /// frame of `dt` seconds. The taller the flame, the more of both.
    pub fn fires(&mut self, flames: &[crate::lights::Flame], eye: Vec3, dt: f32) {
        if dt <= 0.0 || flames.is_empty() {
            return;
        }
        let m = 1.0 / cell_m();
        let mut near: Vec<(f32, &crate::lights::Flame)> = flames.iter().map(|f| (f.heart().distance(eye), f)).filter(|(d, _)| *d < FIRE_RANGE_M * m).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Stratify over the visible range. The closest fallen embers
        // cannot consume the entire smoke budget of a larger fire.
        let stride = near.len().div_ceil(MAX_FIRES).max(1);
        for group in near.chunks(stride) {
            let (d, f) = group[self.rng.next_u32() as usize % group.len()];
            let tall = f.height / m;
            let half = (f.hi - f.lo) * 0.5;
            let foot = (f.lo + f.hi) * 0.5;
            // fewer where they are specks
            let share = 1.0 - 0.7 * d / (FIRE_RANGE_M * m);
            let sparks = self.count(40.0 * tall * share * dt.min(0.1));
            if sparks > 0 {
                self.emit(Emitter {
                    spread: Vec3::new(half.x * 0.7, f.height * 0.2, half.z * 0.7),
                    vel: Vec3::Y * (0.9 + 0.8 * tall) * m,
                    jitter: 0.45 * m,
                    size: small_size(),
                    life: (0.35, 1.0 + tall.min(1.0)),
                    ..Emitter::new(Kind::Spark, foot + Vec3::Y * (half.y + f.height * 0.35), sparks)
                });
            }
            let smoke = self.count(22.0 * tall * share * dt.min(0.1));
            if smoke > 0 {
                self.emit(Emitter {
                    spread: Vec3::new(half.x * 0.5 + 0.06 * f.height, f.height * 0.08, half.z * 0.5 + 0.06 * f.height),
                    vel: Vec3::Y * (1.2 + tall) * m,
                    jitter: 0.17 * m,
                    size: if tall > 0.5 { big_size() } else { small_size() },
                    life: (1.4, 2.4 + tall.min(1.5)),
                    ..Emitter::new(Kind::Smoke, foot + Vec3::Y * (half.y + f.height * 0.72), smoke)
                });
            }
        }
    }

    /// Whole particles for an expected count `x` (random rounding).
    fn count(&mut self, x: f32) -> u32 {
        (x + self.rng.f32()).floor().max(0.0) as u32
    }

    /// Start a frame: forget the last frame's emitters and impacts. Called by
    /// [`Effects::update`]; call it yourself before [`Effects::dig`] or
    /// [`Effects::place`] when they come first in a frame.
    pub fn begin_frame(&mut self) {
        if self.budget_used == 0 && self.emitters.is_empty() && self.impacts.is_empty() && self.splashes.is_empty() {
            return;
        }
        self.emitters.clear();
        self.impacts.clear();
        self.splashes.clear();
        self.small.clear();
        self.budget_used = 0;
    }

    /// Emit from the latest water step and from bodies hitting the water.
    /// Emitters queued earlier this frame (digging, placing) are kept: call
    /// [`Effects::begin_frame`] once at the start of each frame.
    pub fn update(&mut self, sim: &mut Sim) {
        let t = std::time::Instant::now();
        if sim.water.stats.steps != self.last_step {
            self.last_step = sim.water.stats.steps;
            self.emit_water(sim);
        }
        self.emit_bodies(sim);
        self.emit_flights(sim);
        self.emit_crumbs(sim);
        let room = MAX_IMPACTS.saturating_sub(self.impacts.len());
        self.impacts.extend(self.small.drain(..).take(room));
        self.stats.emitters_last = self.emitters.len();
        self.stats.update_us_last = t.elapsed().as_micros() as u64;
        self.stats.update_us_max = self.stats.update_us_max.max(self.stats.update_us_last);
    }

    fn emit_water(&mut self, sim: &mut Sim) {
        let s = 2 * crate::res(); // solid cells per water cell
        let sf = s as f32;
        let cm = cell_m();
        let unit_ms = 0.5 * crate::water::FLOW_MS_PER_UNIT;
        let mut flow: Vec<(IVec3, IVec3)> = sim.water.flow.iter().map(|(&w, &f)| (w, f)).collect();
        flow.sort_unstable_by_key(|e| (e.0.x, e.0.y, e.0.z));
        let (world, water) = (&sim.world, &mut sim.water);
        let (small, big) = (small_size(), big_size());
        for (w, f) in flow {
            if self.budget_used >= MAX_NEW_PER_FRAME / 2 {
                break;
            }
            let base = (w * s).as_vec3();
            let here = water.vol(w);
            if here == 0 {
                continue;
            }
            let top = (w.y as f32 + water.fill_height(world, w).clamp(0.0, 1.0)) * sf;
            let surface = Vec3::new(base.x + sf * 0.5, top + 0.5, base.z + sf * 0.5);
            let cell_box = Vec3::new(sf * 0.5, 0.0, sf * 0.5);
            // A full reservoir also has a vertical flow when it feeds a
            // drain. Only the momentum lost by a free jet or a breaking
            // wave at the exposed surface makes foam and spray.
            let fall = if water.coupled { water.landings.get(&w).copied().unwrap_or(0) } else { -f.y };
            if water.down.contains_key(&w) {
                continue;
            }
            let above = w + IVec3::Y;
            if water.coupled && water.vol(above) > 0 && !water.down.contains_key(&above) {
                continue;
            }
            let dropping = fall > 0 && water.strands && water.falls(world, w);
            if dropping {
                // free fall, not drawn as cells: the water itself, as
                // drops, as many as there is water
                let c = base + Vec3::splat(sf * 0.5);
                let n = self.count(here as f32 / 16.0).clamp(2, 30);
                for (size, count) in [(big, n - n / 3), (small, n / 3)] {
                    self.emit(Emitter {
                        spread: Vec3::splat(sf * 0.5),
                        jitter: 0.12 / cm,
                        vel: Vec3::new(0.0, -3.0 / cm, 0.0),
                        size,
                        life: (1.5, 1.5),
                        ..Emitter::new(Kind::Spray, c, count)
                    });
                }
            }
            if fall > 0 && (water.coupled || fall > 24) && !dropping {
                let below = w - IVec3::Y;
                let room = water.cap(world, below) as i32 - water.vol(below) as i32;
                if water.coupled || room < 32 {
                    // falling water lands here: droplets up and out, foam on
                    // top, and air pulled under that comes back up as bubbles
                    let strength = (fall as f32 / 512.0).sqrt().min(1.5);
                    self.ripple(surface.x, surface.z, sf, 0.12 * strength);
                    // The impact map is momentum in volume units at 3 m/s.
                    // A small fraction becomes short-lived 2.5 cm droplets.
                    let impulse = fall as f32 * 3. / f32::from(crate::water::UNIT);
                    let n = self.count(if water.coupled { impulse * 0.04 / (0.015625 * 1.5) } else { fall as f32 / 96. }).min(10);
                    self.emit(Emitter {
                        spread: cell_box,
                        jitter: 0.6 / cm,
                        up: 2.0 * strength / cm,
                        vel: Vec3::new(0.0, strength / cm, 0.0),
                        size: small,
                        life: (2.0, 2.5),
                        ..Emitter::new(Kind::Spray, surface, n)
                    });
                    self.emit(Emitter { spread: cell_box, size: big, life: (2.0, 5.0), ..Emitter::new(Kind::Foam, surface, n / 2) });
                    let depth = sf * 1.5;
                    let nb = self.count(if water.coupled { 0.5 * impulse } else { fall as f32 / 256. }).min(4);
                    self.emit(Emitter {
                        spread: Vec3::new(sf * 0.5, depth * 0.5, sf * 0.5),
                        jitter: 0.1 / cm,
                        size: small,
                        life: (1.5, 3.0),
                        ..Emitter::new(Kind::Bubble, surface - Vec3::new(0.0, depth * 0.5 + 1.0, 0.0), nb)
                    });
                } else if !water.coupled && self.rng.f32() < fall as f32 / 1024.0 {
                    // free fall: drops peel off the falling sheet
                    let c = base + Vec3::splat(sf * 0.5);
                    self.emit(Emitter {
                        spread: Vec3::splat(sf * 0.5),
                        jitter: 0.3 / cm,
                        vel: Vec3::new(0.0, -1.25 / cm, 0.0),
                        size: small,
                        life: (1.5, 1.5),
                        ..Emitter::new(Kind::Spray, c, 1)
                    });
                }
            }
            // fast flow along the surface: foam, and some spray where fastest
            let hv = Vec2::new(f.x as f32, f.z as f32) * unit_ms;
            let speed = hv.length();
            if speed > 0.25 && water.vol(w + IVec3::Y) == 0 {
                let dir = hv / speed;
                if self.rng.f32() < ((speed - 0.25) * 0.6).min(0.8) {
                    self.emit(Emitter {
                        spread: cell_box,
                        vel: Vec3::new(hv.x, 0.0, hv.y) / cm,
                        size: big,
                        life: (2.0, 5.0),
                        ..Emitter::new(Kind::Foam, surface, 1)
                    });
                }
                if !water.coupled && speed > 0.7 && self.rng.f32() < (speed - 0.7) * 0.15 {
                    self.emit(Emitter {
                        spread: cell_box,
                        vel: Vec3::new(dir.x * speed, 1.0, dir.y * speed) / cm,
                        up: 0.8 / cm,
                        size: small,
                        life: (2.0, 2.0),
                        ..Emitter::new(Kind::Spray, surface, 1)
                    });
                }
            }
        }
    }

    /// Paired crests and troughs follow a moving hull, leaving a widening
    /// wake without adding a net impulse to the ripple field.
    fn wake(&mut self, world: &World, b: &crate::body::VoxelBody, fraction: f32) {
        let velocity = b.linvel * Vec3::new(1.0, 0.0, 1.0);
        let speed = velocity.length();
        if speed < 0.32 || b.sleeping || !(0.015..0.985).contains(&fraction) || self.small.len() + 4 > MAX_IMPACTS {
            return;
        }
        let forward = velocity / speed;
        let side = forward.cross(Vec3::Y);
        let half = b.dims.as_vec3() * 0.5;
        let reach = |axis: Vec3| {
            let local = (b.rot.conjugate() * axis).abs().max(Vec3::splat(0.001));
            (half / local).min_element()
        };
        let width = reach(side);
        let length = reach(forward);
        if width.min(length) < dm() {
            return;
        }
        let centre = b.to_world(half);
        let (lo, hi) = b.world_aabb();
        let power = ((speed - 0.32) * 0.38).min(1.0) * (4.0 * fraction * (1.0 - fraction)).sqrt();
        let radius = (width * 0.48).clamp(1.3 * dm(), 4.0 * dm());
        for outward in [side, -side] {
            let bow = centre + forward * length * 0.48 + outward * width;
            // Find a real wet edge rather than drawing foam on a bank.
            let mut p = bow.floor().as_ivec3();
            p.y = (lo.y + (hi.y - lo.y) * fraction).floor() as i32;
            let top = p.y + 5 * crate::res();
            let bottom = p.y - 5 * crate::res();
            while p.y > bottom && world.material(p) != ids::WATER {
                p.y -= 1;
            }
            while p.y < top && world.material(p) == ids::WATER {
                p.y += 1;
            }
            if p.y == bottom || p.y == top || world.material(p) != ids::AIR {
                continue;
            }
            let lip = Vec3::new(bow.x, p.y as f32 + 0.5, bow.z);
            let stern = lip - forward * radius * 1.6;
            self.ripple(lip.x, lip.z, radius, -0.056 * power);
            self.ripple(stern.x, stern.z, radius, 0.056 * power);
            let n = self.count(power * 3.4);
            self.emit(Emitter {
                spread: Vec3::new(radius, 0.0, radius) * 0.45,
                vel: (outward * 0.38 + forward * 0.12) * speed.min(3.0) / cell_m(),
                life: (0.42, 1.15),
                size: small_size(),
                ..Emitter::new(Kind::Foam, lip, n)
            });
        }
    }

    /// A body entering the water fast throws a ring of spray and foam, and
    /// leaves a trail of bubbles under it.
    fn emit_bodies(&mut self, sim: &Sim) {
        let cm = cell_m();
        let mut wet = Vec::with_capacity(sim.bodies.len());
        for (i, b) in sim.bodies.iter().enumerate() {
            let frac = sim.water_forces.get(i).map_or(0.0, |w| w.fraction);
            // a body seen for the first time does not splash
            let prev = self.wet.iter().find(|e| e.0 == b.id).map_or(frac, |e| e.1);
            wet.push((b.id, frac));
            let speed = -b.linvel.y;
            let rise = frac - prev;
            if rise <= 0.01 || speed <= 0.8 {
                if frac > 0.0 && sim.tick != self.seen_tick {
                    self.wake(&sim.world, b, frac);
                }
                continue;
            }
            let (lo, hi) = b.world_aabb();
            let c = (lo + hi) * 0.5;
            let ext = ((hi - lo) * 0.5).max(Vec3::splat(1.0));
            // The centre may still be above water on first contact.
            let mut p = c.floor().as_ivec3();
            let floor = lo.y.floor() as i32 - crate::res();
            while p.y > floor && c.y - p.y as f32 <= 32.0 * dm() && sim.world.material(p) != ids::WATER {
                p.y -= 1;
            }
            let mut k = 0;
            while sim.world.material(p) == ids::WATER && k < 64 * crate::res() {
                p.y += 1;
                k += 1;
            }
            let surface = Vec3::new(c.x, p.y as f32 + 0.5, c.z);
            let hit = (rise * 20.0).min(1.0) * speed.min(6.0);
            self.splashes.push((surface, hit / 6.0));
            // A large hull can enter over many ticks. Spend the spray
            // budget on its first contact, tapering as it submerges.
            let entry = (1.0 - prev).powi(3);
            let n = self.count(hit * 36.0 * entry).min(MAX_SPLASH);
            // rings start from a few points across the footprint, so a long
            // plank makes interfering rings rather than one big bowl
            let radius = (ext.x.min(ext.z) * 0.5).clamp(2.0 * dm(), 6.0 * dm());
            let strength = 0.031 * speed.min(6.0) * (rise * 10.0).min(1.0) * entry;
            for _ in 0..8 {
                if self.impacts.len() >= MAX_IMPACTS {
                    break;
                }
                let (u, v) = (self.rng.f32() * 2.0 - 1.0, self.rng.f32() * 2.0 - 1.0);
                self.impacts.push([c.x + u * ext.x, c.z + v * ext.z, radius, strength]);
            }
            // Add fine spray at the impact rim around the simulated flights.
            let rim = Vec3::new(ext.x * 0.85, 0.0, ext.z * 0.85);
            if hit > 0.6 && n >= 10 {
                let speed_cells = hit.sqrt() / cm;
                // A broken crown of jets, with the tallest fingers on
                // first contact. Include horizontal drift from the impact.
                let drift = b.linvel * Vec3::new(1.0, 0.0, 1.0) * (0.33 / cm);
                let phase = self.rng.f32() * std::f32::consts::TAU;
                for i in 0..12 {
                    let (s, c) = (phase + i as f32 * std::f32::consts::TAU / 12.0).sin_cos();
                    let side = Vec3::new(c, 0.0, s);
                    let edge = surface + rim * side;
                    let height = (0.48 + self.rng.f32() * 0.68) * (1.0 - prev * 0.55);
                    self.emit(Emitter {
                        spread: rim * 0.14 + Vec3::splat(0.025 / cm),
                        vel: drift + (side * 0.68 + Vec3::Y * height) * speed_cells,
                        up: speed_cells * height,
                        jitter: speed_cells * 0.46,
                        size: if i % 4 == 0 && hit > 2.0 { big_size() } else { small_size() },
                        life: (0.4, 1.35),
                        ..Emitter::new(Kind::Spray, edge + Vec3::Y * 0.05 / cm, n / 10)
                    });
                }
            }
            // foam left on the surface around it
            self.emit(Emitter { spread: rim, ring: 0.3 / cm, size: small_size(), life: (1.0, 3.0), ..Emitter::new(Kind::Foam, surface, n / 4) });
            // air dragged under comes back up around and below the body
            let depth = (surface.y - lo.y).max(dm());
            self.emit(Emitter {
                spread: Vec3::new(ext.x * 0.9, depth * 0.5, ext.z * 0.9),
                jitter: 0.15 / cm,
                size: small_size(),
                life: (1.5, 3.5),
                ..Emitter::new(Kind::Bubble, surface - Vec3::new(0.0, depth * 0.5 + 1.0, 0.0), n / 2)
            });
        }
        self.wet = wet;
    }

    /// Only the simulation advances airborne water. Draw a short, solid
    /// trail behind each leading edge. A hit removes the whole parcel,
    /// including when it strikes a moving surface ahead of the forecast.
    fn emit_flights(&mut self, sim: &Sim) {
        let tick = sim.tick.saturating_sub(1);
        let cm = cell_m();
        let dt = crate::sim::DT as f32;
        let span = 0.05;
        let drops = sim.water.drops;
        for f in &sim.water.flights {
            if tick < f.launch || (tick == f.launch && !drops) || tick >= f.land {
                continue;
            }
            let (pos, vel) = f.sample(tick);
            let cells = f.units as f32 / crate::water::UNITS_PER_M3 / cm.powi(3);
            if drops {
                // A parcel of falling water is a lump: one cube of about
                // its volume, or a few of them nose to tail.
                let size = (cells.cbrt() * 0.8).round().clamp(1.0, 6.0);
                let n = (cells / size.powi(3)).round().clamp(1.0, 4.0);
                let stride = size / vel.length().max(1.0);
                self.emit(Emitter { vel, size: size as u32, life: (stride, stride), ..Emitter::new(Kind::Parcel, pos, n as u32) });
                continue;
            }
            // A filament covers at most 50 ms of the path. Widen it if
            // the volume fills more than a line of single voxels.
            let length = (f.vel.length() * span).max(1.0);
            let size = (cells / length).sqrt().min(cells.cbrt()).round().clamp(1.0, 15.0);
            let full = (length / size).min(cells / size.powi(3)).round().max(1.);
            let trail = span.min((tick - f.launch) as f32 * dt);
            let n = (full * trail / span).ceil() as u32;
            let stride = trail / n as f32;
            self.emit(Emitter { vel, size: size as u32, life: (stride, stride), ..Emitter::new(Kind::Parcel, pos, n) });
        }
        // Use the deposits that actually reached water. A predicted landing
        // on the other side of a moving obstacle must never leave a ring.
        let diameter = 2. * dm();
        for &(t, w, units) in &sim.water.arrivals {
            if t >= self.seen_tick {
                let p = (w.as_vec3() + 0.5) * diameter;
                self.ripple(p.x, p.z, diameter, (units as f32 * 0.00012).min(0.09));
            }
        }
        self.seen_tick = sim.tick;
    }
    /// Tiny parts that crumbled away: a chip per cell or two, falling from
    /// where the part was, at its speed.
    // Coarse rotating shards, then a slower cloud of suspended fines.
    fn fragments(&mut self, at: Vec3, material: crate::world::MaterialId, radius: f32, vel: Vec3, n: u32) {
        let m = 1.0 / cell_m();
        let spread = Vec3::splat(radius.min(0.24 * m));
        self.emit(Emitter {
            material,
            spread,
            vel,
            jitter: 1.6 * m,
            up: 1.7 * m,
            size: big_size().min(radius.ceil().max(1.0) as u32),
            life: (0.6, 1.65),
            ..Emitter::new(Kind::Debris, at, n / 2)
        });
        self.emit(Emitter {
            material,
            spread,
            vel: vel * 0.21 + Vec3::Y * (0.36 * m),
            jitter: 1.12 * m,
            ring: 0.46 * m,
            size: small_size(),
            life: (0.28, 0.85),
            ..Emitter::new(Kind::Mote, at, n * 3)
        });
    }

    /// Keep the dust from small dislodged parts out of a sculpt stroke.
    pub fn quiet_sculpt(&mut self, tick: u64, at: Vec3, radius: i32) {
        self.quiet_soil.retain(|&(until, _, _)| until >= tick);
        if self.quiet_soil.len() >= 16 {
            self.quiet_soil.remove(0);
        }
        self.quiet_soil.push((tick + 30, at, (radius as f32 * 2.3).powi(2)));
    }

    fn emit_crumbs(&mut self, sim: &Sim) {
        self.quiet_soil.retain(|&(until, _, _)| until >= sim.tick);
        if sim.crumbs.last().is_some_and(|c| c.serial < self.crumb_seen) {
            self.crumb_seen = 0; // a new simulation
        }
        let cm = cell_m();
        for i in 0..sim.crumbs.len() {
            let c = sim.crumbs[i];
            if c.serial <= self.crumb_seen || self.quiet_soil.iter().any(|&(_, at, r2)| at.distance_squared(c.at) <= r2) {
                continue;
            }
            let leaf = crate::material::is_foliage(c.material);
            // a few chips where something broke, not a cloud: the pieces
            // themselves are what is seen
            let n = c.cells.div_ceil(6).clamp(1, if leaf { 8 } else { 5 });
            let radius = (c.cells as f32).cbrt() * 0.42;
            if !leaf && c.cells >= 48 {
                self.fragments(c.at, c.material, radius, c.vel, 2);
            }
            self.emit(Emitter {
                spread: Vec3::splat(radius),
                vel: c.vel,
                jitter: if leaf { 0.5 } else { 1.2 } / cm,
                size: small_size(),
                material: c.material,
                life: (2.0, 3.5),
                ..Emitter::new(if leaf { Kind::Leaf } else { Kind::Debris }, c.at, n)
            });
        }
        if let Some(c) = sim.crumbs.last() {
            self.crumb_seen = c.serial;
        }
    }

    /// Effects for removing the cells of `shape` from `world` (call before
    /// the edit is applied): chips of the removed materials thrown out, and
    /// bubbles where the brush digs under water. The chips go with what is
    /// taken: a cell or two gives a puff of crumbs no larger than the cut,
    /// a brush a spray, and only cuts of 10 cm or more throw lumps.
    pub fn dig(&mut self, world: &World, shape: &EditShape) {
        let (lo, hi) = shape.bounds();
        let size = (hi - lo).as_vec3();
        let centre = (lo + hi).as_vec3() * 0.5;
        let cm = cell_m();
        let volume = size.x * size.y * size.z;
        // how big the cut is next to a 10 cm block, 0.1 at the least
        let scale = (size.min_element() / dm()).clamp(0.1, 1.0);
        let biggest = (size.min_element().max(1.0) as u32).max(1);
        // sample the brush: each sample with a removable material throws a chip
        let samples = (volume.sqrt().ceil() as usize).clamp(1, 48);
        let mut wet = 0;
        let mut chips = 0;
        for _ in 0..samples {
            let p = lo.as_vec3() + Vec3::new(self.rng.f32(), self.rng.f32(), self.rng.f32()) * size;
            let c = p.floor().as_ivec3();
            if !shape.contains(c) {
                continue;
            }
            let m = world.material(c);
            if m == ids::WATER {
                wet += 1;
            }
            if !blocks_ray(m) {
                continue;
            }
            if !crate::material::is_foliage(m) && chips < 3 && scale >= 1.0 {
                self.fragments(p, m, size.min_element() * 0.22, Vec3::ZERO, 8);
                chips += 1;
            }
            let out = (p - centre).normalize_or_zero();
            let speed = (1.0 + 2.0 * self.rng.f32()) * scale / cm;
            let size = small_size().max(big_size() * (self.rng.f32() < 0.3) as u32).min(biggest);
            self.emit(Emitter {
                vel: (out + Vec3::Y * 0.8) * speed,
                jitter: 0.4 * scale / cm,
                size,
                material: m,
                life: if scale < 1.0 { (0.4, 0.9) } else { (2.5, 4.0) },
                ..Emitter::new(if crate::material::is_foliage(m) { Kind::Leaf } else { Kind::Debris }, p, 1)
            });
        }
        if wet > 0 {
            self.emit(Emitter { spread: size * 0.4, jitter: 0.2 / cm, size: small_size(), life: (1.0, 3.0), ..Emitter::new(Kind::Bubble, centre, wet * 3) });
        }
    }

    /// Effects for filling `shape` with `material` (call before the edit is
    /// applied): placing a solid into water pushes the air around it out as
    /// bubbles and stirs the surface.
    pub fn place(&mut self, world: &World, shape: &EditShape, material: MaterialId) {
        if !blocks_ray(material) {
            return;
        }
        let (lo, hi) = shape.bounds();
        let size = (hi - lo).as_vec3();
        let mut wet = 0;
        for _ in 0..32 {
            let c = (lo.as_vec3() + Vec3::new(self.rng.f32(), self.rng.f32(), self.rng.f32()) * size).floor().as_ivec3();
            if shape.contains(c) && world.material(c) == ids::WATER {
                wet += 1;
            }
        }
        let centre = (lo + hi).as_vec3() * 0.5;
        if wet == 0 {
            self.emit(Emitter {
                spread: size * 0.65,
                jitter: 0.35 / cell_m(),
                vel: Vec3::Y * (0.32 / cell_m()),
                material,
                size: small_size().min(size.min_element().max(1.0) as u32),
                life: (0.12, 0.28),
                ..Emitter::new(Kind::Debris, centre, ((size.x * size.y * size.z).sqrt().ceil() as u32).clamp(1, 6))
            });
            return;
        }
        self.emit(Emitter { spread: size * 0.6, jitter: 0.25 / cell_m(), size: small_size(), life: (1.0, 3.0), ..Emitter::new(Kind::Bubble, centre, wet * 4) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_world, GenParams};
    use crate::scenario::{acceptance_commands, OPEN_TICK};

    #[test]
    fn wake_tracks_the_wet_sides_and_stops_at_rest() {
        let mut world = World::new();
        let r = crate::res();
        world.fill_box(IVec3::splat(-10 * r), IVec3::new(10 * r, 0, 10 * r), ids::WATER);
        let mut hull = crate::body::VoxelBody::from_world_cells(1, &[(IVec3::new(-4, -1, -2) * r, ids::LOG), (IVec3::new(4, 1, 2) * r, ids::LOG)]);
        let mut fx = Effects::new();
        fx.wake(&world, &hull, 0.5);
        assert!(fx.small.is_empty());
        hull.linvel = Vec3::X * 2.0;
        fx.wake(&world, &hull, 1.0);
        fx.wake(&World::new(), &hull, 0.5);
        assert!(fx.small.is_empty());
        fx.wake(&world, &hull, 0.5);
        assert_eq!(fx.small.len(), 4);
        assert!(fx.small[0][1] * fx.small[2][1] < 0.0);
        for pair in fx.small.chunks_exact(2) {
            assert!(pair[0][0] > pair[1][0]);
            assert_eq!(pair[0][3], -pair[1][3]);
        }
    }

    /// Opening the acceptance dam makes water fall into the channel and run
    /// fast: spray, foam and bubbles are requested, stay within the frame
    /// budget, and the water itself is untouched by them (same digest with
    /// and without effects).
    #[test]
    fn effects_follow_the_flow_and_change_nothing() {
        let p = GenParams::acceptance(1);
        let mut a = Sim::new(generate_world(&p));
        let mut b = Sim::new(generate_world(&p));
        for c in acceptance_commands(1) {
            a.submit_timed(c.clone());
            b.submit_timed(c);
        }
        let mut fx = Effects::new();
        let mut kinds = [0u64; Kind::Parcel as usize + 1];
        while a.tick < OPEN_TICK + 300 {
            a.step();
            b.step();
            fx.begin_frame();
            fx.update(&mut a);
            let frame: u32 = fx.emitters.iter().map(|e| e.count).sum();
            assert!(frame <= MAX_NEW_PER_FRAME);
            for e in &fx.emitters {
                kinds[e.kind as usize] += e.count as u64;
            }
            if a.tick == OPEN_TICK {
                assert_eq!(fx.stats.emitted, 0, "still water throws nothing");
            }
            assert!(fx.impacts.len() <= MAX_IMPACTS);
        }
        println!("effects: emitted {}, by kind {kinds:?}, update max {} us", fx.stats.emitted, fx.stats.update_us_max);
        assert!(kinds[Kind::Spray as usize] > 100, "flowing water should throw spray");
        assert!(kinds[Kind::Foam as usize] > 0, "fast flow should leave foam");
        assert!(kinds[Kind::Bubble as usize] > 0, "the falling water should churn bubbles");
        assert_eq!(a.digest(), b.digest(), "effects must not touch the simulation");
    }

    /// Digging throws chips of what was there; digging or placing under water
    /// makes bubbles.
    #[test]
    fn quiet_strokes_filter_only_nearby_support_dust_for_a_short_time() {
        let mut fx = Effects::new();
        let mut sim = Sim::new(World::with_chunks(glam::IVec3::ONE));
        let mut chip = crate::sim::Crumb { serial: 1, at: Vec3::ONE, vel: Vec3::ZERO, material: ids::DIRT, cells: 12 };
        fx.quiet_sculpt(0, Vec3::ZERO, 5);
        sim.crumbs.push(chip);
        fx.emit_crumbs(&sim);
        assert!(fx.emitters.is_empty());
        chip.serial = 2;
        chip.at = Vec3::X * 20.;
        sim.crumbs.push(chip);
        fx.emit_crumbs(&sim);
        assert!(!fx.emitters.is_empty());
        fx.begin_frame();
        sim.tick = 31;
        chip.serial = 3;
        chip.at = Vec3::ONE;
        sim.crumbs.push(chip);
        fx.emit_crumbs(&sim);
        assert!(!fx.emitters.is_empty());
    }

    #[test]
    fn only_flames_near_the_eye_throw_sparks_and_smoke() {
        let m = 1.0 / cell_m();
        let flame =
            |x: f32| crate::lights::Flame { lo: Vec3::X * x * m, hi: (Vec3::X * x + 0.1) * m, height: 0.4 * m, radiance: Vec3::ONE, cells: 4, beat: 0.0 };
        let mut fx = Effects::new();
        for _ in 0..60 {
            fx.fires(&[flame(3.0), flame(90.0)], Vec3::ZERO, 1.0 / 60.0);
        }
        for kind in [Kind::Spark, Kind::Smoke] {
            let n: u32 = fx.emitters.iter().filter(|e| e.kind == kind).map(|e| e.count).sum();
            assert!((2..=24).contains(&n), "{kind:?}: {n} a second");
        }
        assert!(fx.emitters.iter().all(|e| e.pos.x < 4.0 * m));
        fx.begin_frame();
        fx.fires(&[flame(3.0)], Vec3::ZERO, 0.0);
        assert!(fx.emitters.is_empty(), "nothing while the game stands still");
    }

    #[test]
    fn digging_and_placing_emit_chips_and_bubbles() {
        let world = generate_world(&GenParams::acceptance(1));
        let lay = crate::gen::AcceptanceLayout::at_res(1);
        let mut fx = Effects::new();
        // a ball in the ground away from the water
        let ground = IVec3::new(4, lay.ground - 6, 4);
        fx.dig(&world, &EditShape::Sphere { center: ground, radius: 3.0 });
        assert!(fx.emitters.iter().any(|e| e.kind == Kind::Debris && blocks_ray(e.material)));
        fx.begin_frame();
        assert!(fx.emitters.is_empty());
        fx.place(&world, &EditShape::Cell(ground + IVec3::Y * 12), ids::PLANKS);
        assert!(fx.emitters.iter().any(|e| e.kind == Kind::Debris && e.material == ids::PLANKS));
        fx.begin_frame();
        // stone placed into the middle of the reservoir
        let (r0, r1) = lay.reservoir;
        let mid = (r0 + r1) / 2;
        let c = IVec3::new(mid.x, lay.reservoir_level - 3, mid.z);
        assert_eq!(world.material(c), ids::WATER, "the reservoir holds water");
        fx.place(&world, &EditShape::Sphere { center: c, radius: 1.5 }, ids::STONE);
        assert!(fx.emitters.iter().any(|e| e.kind == Kind::Bubble && e.count > 0));
    }
}
