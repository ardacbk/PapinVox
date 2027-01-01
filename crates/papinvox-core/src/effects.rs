//! Visual effects, for the eye only: spray, foam, bubbles, debris, motes
//! and rain.
//! The particles themselves live and move on the GPU (papinvox-render); this
//! side only decides, from the simulation, where new ones appear: a short
//! list of emitters per frame. Nothing here is fed back into the simulation,
//! so effects are not part of the state, the digest or checkpoints.

use crate::material::{blocks_ray, ids, is_empty, is_water};
use crate::rng::Rng;
use crate::sim::Sim;
use crate::water::shown_surface;
use crate::world::{EditShape, MaterialId, World, BRICK};
use glam::{IVec3, Vec2, Vec3};

mod weather;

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
    /// A leaf of four cubes that tumbles down, and lies for a while where it
    /// lands or floats on the water. (Of `size` [`LEAF_BOUND`]: one that the
    /// simulation knows ([`crate::leaves`]), straight along `vel` but for its
    /// tumbling and there when its `life` is over; `up` is its seed.)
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
    /// A cube of dust, of powder snow or of a flake, carried by the air as
    /// it is where the cube is (the renderer is told of it).
    Dust = 13,
    /// The cubes of a lightning bolt. They stand in a row from `pos` along
    /// `vel` (cells), each `up` of it from the last.
    Bolt = 14,
    /// A mark in a view of loads, for one frame: `material` 0 to 255 is how
    /// much of its strength a place is asked for, 200 being all of it. Seen
    /// through everything.
    Gauge = 15,
}

/// The size of a leaf that is bound for a place (effects.wgsl `LEAF_BOUND`).
pub const LEAF_BOUND: u32 = 8;
/// The size of a rag of cloth: it goes as a leaf does, and its `material` is a
/// colour, 3 bits of red, 3 of green and 2 of blue (effects.wgsl `RAG`).
pub const RAG: u32 = 9;
/// The cubes of a leaf.
pub const LEAF_CUBES: u32 = 4;
/// At most so many leaves of the simulation are taken up in a frame: more
/// (a world that was loaded while a tree came down) in the next ones.
const LEAVES_A_FRAME: usize = 1500;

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
    /// `count` particles that stay where they start, for a second or two.
    pub fn new(kind: Kind, pos: Vec3, count: u32) -> Self {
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
    scrap_seen: u64,
    /// Leaves below this number are on their way already.
    leaf_next: u64,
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
    crate::RES as f32
}

/// The usual drop and foam sizes, 2.5 and 5 cm.
const SMALL: u32 = crate::RES as u32 / 4;
const BIG: u32 = crate::RES as u32 / 2;
/// Columns of falling water that throw spray up in a tick.
const FALLS_A_TICK: f32 = 40.0;

impl Effects {
    /// Carry the skin of the cut in low arcs towards the bank that
    /// actually received it. Sample columns, not the volume of the edit.
    /// Every strip stays within the frame budget even on a 1.25 cm grid.
    pub fn earth(&mut self, changes: &crate::world::ChangeSet, at: IVec3, radius: i32) {
        const SECTORS: usize = 48;
        let r = radius.clamp(1, 10 * crate::RES);
        let reach = r + (2 * r / 3).max(1);
        let step = ((reach + 23) / 24).max(1);
        let span = reach / step;
        let side = 2 * span + 1;
        let mut samples = vec![None; (side * side) as usize];
        for run in changes.runs().iter() {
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
            size: SMALL,
            ..Emitter::new(Kind::Spray, lip, 7)
        });
        self.emit(Emitter { spread: Vec3::splat(radius * 0.5), vel: wake * dm() * 3.1, life: (0.45, 1.12), size: SMALL, ..Emitter::new(Kind::Foam, tail, 9) });
    }

    /// The rim and aerated centre follow the actual transfer volume.
    pub fn pump(&mut self, at: Vec3, drain: bool, litres: f32) {
        let scale = (litres / 1024.0).cbrt().clamp(0.1, 1.0);
        let r = scale / crate::VOXEL_M;
        let n = (scale * 300.0) as u32;
        self.splashes.push((at, scale * 0.7));
        self.ripple(at.x, at.z, 0.5 * r, if drain { -0.22 } else { 0.28 } * scale);
        let rim = Vec3::new(0.46, 0.0, 0.46) * r;
        self.emit(Emitter { spread: rim, ring: if drain { -r } else { r }, life: (0.5, 1.3), size: SMALL, ..Emitter::new(Kind::Foam, at, n / 2) });
        if !drain {
            self.emit(Emitter {
                spread: rim,
                ring: 1.7 * r,
                jitter: 0.8 * r,
                up: 3.5 * r,
                life: (0.45, 1.1),
                size: SMALL,
                ..Emitter::new(Kind::Spray, at + Vec3::Y * 0.35 * r, n)
            });
            self.emit(Emitter { spread: rim, jitter: 0.3 * r, life: (0.8, 1.6), size: SMALL, ..Emitter::new(Kind::Bubble, at, n / 3) });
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
            scrap_seen: 0,
            leaf_next: 0,
            quiet_soil: Vec::new(),
        }
    }

    /// Queue an emitter, trimmed to what is left of this frame's budget.
    pub fn emit(&mut self, mut e: Emitter) {
        let left = MAX_NEW_PER_FRAME - self.budget_used;
        if e.kind == Kind::Leaf {
            // (whole leaves)
            e.count = (e.count * LEAF_CUBES).min(left / LEAF_CUBES * LEAF_CUBES);
            e.size = if matches!(e.size, LEAF_BOUND | RAG) { e.size } else { 1 };
        }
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
        let m = 1.0 / crate::VOXEL_M; // cells per metre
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
        let m = 1.0 / crate::VOXEL_M;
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
                vel: Vec3::new(drift.x, -0.75, drift.y) * m,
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
                size: SMALL,
                life: (4.0, 9.0),
                ..Emitter::new(Kind::Mote, eye - Vec3::Y * 0.2 * m, pollen)
            });
        }
    }

    /// A short burst of steam at each wet face. Escape through the air
    /// adjacent to a wick or up the contiguous water column.
    pub fn quench(&mut self, world: &World, contacts: &[Vec3]) {
        let cpm = 1. / crate::VOXEL_M;
        for &p in contacts {
            let base = p.floor().as_ivec3();
            let mut at = None;
            for dir in [IVec3::Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z, IVec3::NEG_Y, IVec3::ZERO] {
                let mut c = base + dir;
                let mut m = world.material(c);
                if m == ids::WATER {
                    for _ in 0..(4 * crate::RES) {
                        c += IVec3::Y;
                        m = world.material(c);
                        if m != ids::WATER {
                            break;
                        }
                    }
                }
                if is_empty(m) {
                    at = Some(c.as_vec3() + 0.5);
                    break;
                }
            }
            if let Some(origin) = at {
                self.emit(Emitter {
                    spread: Vec3::splat(0.42),
                    vel: Vec3::Y * cpm * 1.2,
                    jitter: 0.34 * cpm,
                    size: SMALL,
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
        let m = 1.0 / crate::VOXEL_M;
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
                    size: SMALL,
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
                    size: if tall > 0.5 { BIG } else { SMALL },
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
    /// (Falls that nothing disturbs throw spray where [`Sim::watch`] looks.)
    /// Emitters queued earlier this frame (digging, placing) are kept: call
    /// [`Effects::begin_frame`] once at the start of each frame.
    pub fn update(&mut self, sim: &mut Sim) {
        let t = std::time::Instant::now();
        if sim.sight.stats.steps != self.last_step {
            self.last_step = sim.sight.stats.steps;
            self.emit_water(sim);
        }
        self.emit_bodies(sim);
        self.emit_flights(sim);
        self.emit_crumbs(sim);
        self.emit_scraps(sim);
        self.emit_leaves(sim);
        let room = MAX_IMPACTS.saturating_sub(self.impacts.len());
        self.impacts.extend(self.small.drain(..).take(room));
        self.stats.emitters_last = self.emitters.len();
        self.stats.update_us_last = t.elapsed().as_micros() as u64;
        self.stats.update_us_max = self.stats.update_us_max.max(self.stats.update_us_last);
    }

    /// Spray, foam and bubbles where water comes down or breaks.
    fn emit_water(&mut self, sim: &Sim) {
        let cm = crate::VOXEL_M;
        let (small, big) = (SMALL, BIG);
        // what came down in the step, and what falls all the time
        let mut landings = sim.sight.landings.clone();
        landings.extend(sim.sight.chart.feet().iter().filter(|f| f.natural).map(|f| f.in_a_tick()));
        // (of a wide fall a part of it each time, all along)
        let share = (FALLS_A_TICK / landings.len().max(1) as f32).min(1.0);
        for l in landings {
            if share < 1.0 && self.rng.f32() >= share {
                continue;
            }
            let Some(level) = shown_surface(&sim.world, l.at, 4 * BRICK) else { continue };
            let surface = Vec3::new(l.at.x, level + 0.5, l.at.z);
            // what the water it falls into has to take up, N s
            let push = l.units as f32 / crate::water::LITRE as f32 * -l.vel.y.min(0.0);
            let strength = (push * 0.5).sqrt().min(1.5);
            let area = Vec3::new(0.5 * dm(), 0.0, 0.5 * dm());
            if self.rng.f32() < 0.25 {
                self.ripple(surface.x, surface.z, dm(), (0.08 * strength).min(0.09));
            }
            let n = self.count(push * 1.6).min(10);
            self.emit(Emitter {
                spread: area,
                jitter: 0.6 / cm,
                up: 2.0 * strength / cm,
                vel: Vec3::new(0.0, strength / cm, 0.0),
                size: small,
                life: (0.6, 1.6),
                ..Emitter::new(Kind::Spray, surface, n)
            });
            let foam = self.count(push * 0.5).min(3);
            self.emit(Emitter { spread: area, vel: l.vel.with_y(0.0) * (0.5 / cm), size: big, life: (1.0, 3.0), ..Emitter::new(Kind::Foam, surface, foam) });
            let bubbles = self.count(push * 0.4).min(3);
            self.emit(Emitter {
                spread: area + Vec3::Y * dm(),
                jitter: 0.1 / cm,
                size: small,
                life: (1.0, 2.0),
                ..Emitter::new(Kind::Bubble, surface - Vec3::Y * (1.5 * dm() + 1.0), bubbles)
            });
        }
        // fast water breaks up and carries foam along
        let rapids = &sim.sight.rapids;
        let share = (600.0 / rapids.len().max(1) as f32).min(1.0);
        for &(at, v) in rapids {
            let speed = v.length();
            if self.rng.f32() < share * ((speed - 1.0) * 0.12).min(0.2) {
                self.emit(Emitter {
                    spread: Vec3::new(0.5 * dm(), 0.0, 0.5 * dm()),
                    vel: v / cm,
                    size: big,
                    life: (0.8, 2.5),
                    ..Emitter::new(Kind::Foam, at + Vec3::Y * 0.5, 1)
                });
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
            let top = p.y + 5 * crate::RES;
            let bottom = p.y - 5 * crate::RES;
            while p.y > bottom && world.material(p) != ids::WATER {
                p.y -= 1;
            }
            while p.y < top && world.material(p) == ids::WATER {
                p.y += 1;
            }
            if p.y == bottom || p.y == top || !is_empty(world.material(p)) {
                continue;
            }
            let lip = Vec3::new(bow.x, p.y as f32 + 0.5, bow.z);
            let stern = lip - forward * radius * 1.6;
            self.ripple(lip.x, lip.z, radius, -0.056 * power);
            self.ripple(stern.x, stern.z, radius, 0.056 * power);
            let n = self.count(power * 3.4);
            self.emit(Emitter {
                spread: Vec3::new(radius, 0.0, radius) * 0.45,
                vel: (outward * 0.38 + forward * 0.12) * speed.min(3.0) / crate::VOXEL_M,
                life: (0.42, 1.15),
                size: SMALL,
                ..Emitter::new(Kind::Foam, lip, n)
            });
        }
    }

    /// A body entering the water fast throws a ring of spray and foam, and
    /// leaves a trail of bubbles under it.
    fn emit_bodies(&mut self, sim: &Sim) {
        let cm = crate::VOXEL_M;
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
            let floor = lo.y.floor() as i32 - crate::RES;
            while p.y > floor && c.y - p.y as f32 <= 32.0 * dm() && sim.world.material(p) != ids::WATER {
                p.y -= 1;
            }
            let mut k = 0;
            while sim.world.material(p) == ids::WATER && k < 64 * crate::RES {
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
                        size: if i % 4 == 0 && hit > 2.0 { BIG } else { SMALL },
                        life: (0.4, 1.35),
                        ..Emitter::new(Kind::Spray, edge + Vec3::Y * 0.05 / cm, n / 10)
                    });
                }
            }
            // foam left on the surface around it
            self.emit(Emitter { spread: rim, ring: 0.3 / cm, size: SMALL, life: (1.0, 3.0), ..Emitter::new(Kind::Foam, surface, n / 4) });
            // air dragged under comes back up around and below the body
            let depth = (surface.y - lo.y).max(dm());
            self.emit(Emitter {
                spread: Vec3::new(ext.x * 0.9, depth * 0.5, ext.z * 0.9),
                jitter: 0.15 / cm,
                size: SMALL,
                life: (1.5, 3.5),
                ..Emitter::new(Kind::Bubble, surface - Vec3::new(0.0, depth * 0.5 + 1.0, 0.0), n / 2)
            });
        }
        self.wet = wet;
    }

    /// Loose drops and the water in the buckets of bodies, drawn anew each
    /// frame where the simulation has them, as cubes of their volume. (What
    /// pours over a lip falls through cells of the world.)
    fn emit_flights(&mut self, sim: &Sim) {
        let dt = crate::sim::DT as f32;
        // a big drop is a cluster of cubes; `look` tells them apart, and is
        // the same for one water from frame to frame
        let mut parcel = |at: Vec3, units: i32, look: i32| {
            let edge = crate::water::cube(units);
            let size = edge.round().clamp(1.0, 4.0);
            let count = (edge / size).powi(3).round().clamp(1.0, 12.0) as u32;
            let spread = if count > 1 { Vec3::splat(0.5 * edge) } else { Vec3::ZERO };
            let material = (look as u32).wrapping_mul(0x9E37_79B1).to_be_bytes()[0].into();
            self.emit(Emitter { size: size as u32, spread, material, life: (dt, dt), ..Emitter::new(Kind::Parcel, at, count) });
        };
        for d in &sim.sight.drops {
            parcel(d.pos, d.units, d.units);
        }
        for b in &sim.bodies {
            let Ok(i) = sim.sight.held.binary_search_by_key(&b.id, |h| h.0) else { continue };
            for (k, &(at, units)) in sim.sight.held[i].1.iter().enumerate() {
                parcel(b.to_world(at), units, k as i32);
            }
        }
        self.seen_tick = sim.tick;
    }

    // Coarse rotating shards, then a slower cloud of suspended fines.
    fn fragments(&mut self, at: Vec3, material: crate::world::MaterialId, radius: f32, vel: Vec3, n: u32) {
        let m = 1.0 / crate::VOXEL_M;
        let spread = Vec3::splat(radius.min(0.24 * m));
        self.emit(Emitter {
            material,
            spread,
            vel,
            jitter: 1.6 * m,
            up: 1.7 * m,
            size: BIG.min(radius.ceil().max(1.0) as u32),
            life: (0.6, 1.65),
            ..Emitter::new(Kind::Debris, at, n / 2)
        });
        self.emit(Emitter {
            material,
            spread,
            vel: vel * 0.21 + Vec3::Y * (0.36 * m),
            jitter: 1.12 * m,
            ring: 0.46 * m,
            size: SMALL,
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

    fn emit_leaves(&mut self, sim: &Sim) {
        let air = sim.leaves.air();
        if air.last().is_some_and(|l| l.id + 1 < self.leaf_next) {
            self.leaf_next = 0; // another simulation
        }
        let new = &air[air.partition_point(|l| l.id < self.leaf_next)..];
        for l in new.iter().take(LEAVES_A_FRAME) {
            use crate::leaves::End;
            let left = l.lands.saturating_sub(sim.tick) as f32 / crate::sim::TICK_HZ as f32;
            let (size, stays) = match l.end {
                End::Lies => (LEAF_BOUND, 0.0),
                End::Floats => (1, 15.0 + (l.seed() % 16) as f32),
                End::Away => (1, 0.0),
            };
            self.leaf_next = l.id + 1;
            self.emit(Emitter {
                material: l.material,
                vel: l.velocity(),
                up: if size == LEAF_BOUND { l.seed() as f32 } else { 0.0 },
                size,
                life: (left + stays, left + stays),
                ..Emitter::new(Kind::Leaf, l.at(sim.tick), 1)
            });
        }
    }

    fn emit_crumbs(&mut self, sim: &Sim) {
        self.quiet_soil.retain(|&(until, _, _)| until >= sim.tick);
        if sim.crumbs.last().is_some_and(|c| c.serial < self.crumb_seen) {
            self.crumb_seen = 0; // a new simulation
        }
        let cm = crate::VOXEL_M;
        for i in 0..sim.crumbs.len() {
            let c = sim.crumbs[i];
            if c.serial <= self.crumb_seen || self.quiet_soil.iter().any(|&(_, at, r2)| at.distance_squared(c.at) <= r2) {
                continue;
            }
            if crate::material::is_foliage(c.material) {
                continue; // (each of them falls by itself)
            }
            // a few chips where something broke, not a cloud: the pieces
            // themselves are what is seen
            let n = c.cells.div_ceil(6).clamp(1, 5);
            let radius = (c.cells as f32).cbrt() * 0.42;
            if c.cells >= 48 {
                self.fragments(c.at, c.material, radius, c.vel, 2);
            }
            self.emit(Emitter {
                spread: Vec3::splat(radius),
                vel: c.vel,
                jitter: 1.2 / cm,
                size: SMALL,
                material: c.material,
                life: (2.0, 3.5),
                ..Emitter::new(Kind::Debris, c.at, n)
            });
        }
        if let Some(c) = sim.crumbs.last() {
            self.crumb_seen = c.serial;
        }
    }

    /// What was cut out of a cloth flutters down, four cells to a rag.
    fn emit_scraps(&mut self, sim: &Sim) {
        let last = sim.scraps.back().map_or(0, |s| s.serial);
        if last < self.scrap_seen {
            self.scrap_seen = 0; // a new simulation
        }
        let cm = crate::VOXEL_M;
        let seen = std::mem::replace(&mut self.scrap_seen, last);
        for s in sim.scraps.iter().filter(|s| s.serial > seen) {
            let bits = |shift: u32, n: u32| (((s.colour >> shift & 255) * ((1 << n) - 1) + 127) / 255) as MaterialId;
            self.emit(Emitter {
                spread: Vec3::splat((s.cells as f32).sqrt() * 0.5),
                vel: s.vel * 0.5,
                jitter: 0.5 / cm,
                size: RAG,
                material: bits(16, 3) << 5 | bits(8, 3) << 2 | bits(0, 2),
                life: (9.0, 16.0),
                ..Emitter::new(Kind::Leaf, s.at, s.cells.div_ceil(LEAF_CUBES))
            });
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
        let cm = crate::VOXEL_M;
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
            if is_water(m) {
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
            let size = SMALL.max(BIG * (self.rng.f32() < 0.3) as u32).min(biggest);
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
            self.emit(Emitter { spread: size * 0.4, jitter: 0.2 / cm, size: SMALL, life: (1.0, 3.0), ..Emitter::new(Kind::Bubble, centre, wet * 3) });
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
            if shape.contains(c) && is_water(world.material(c)) {
                wet += 1;
            }
        }
        let centre = (lo + hi).as_vec3() * 0.5;
        if wet == 0 {
            self.emit(Emitter {
                spread: size * 0.65,
                jitter: 0.35 / crate::VOXEL_M,
                vel: Vec3::Y * (0.32 / crate::VOXEL_M),
                material,
                size: SMALL.min(size.min_element().max(1.0) as u32),
                life: (0.12, 0.28),
                ..Emitter::new(Kind::Debris, centre, ((size.x * size.y * size.z).sqrt().ceil() as u32).clamp(1, 6))
            });
            return;
        }
        self.emit(Emitter { spread: size * 0.6, jitter: 0.25 / crate::VOXEL_M, size: SMALL, life: (1.0, 3.0), ..Emitter::new(Kind::Bubble, centre, wet * 4) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_world, GenParams};
    use crate::scenario::{acceptance_commands, OPEN_TICK};
    use crate::RES;

    #[test]
    fn wake_tracks_the_wet_sides_and_stops_at_rest() {
        let mut world = World::new();
        let r = crate::RES;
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
        let p = GenParams::acceptance();
        let mut a = Sim::new(generate_world(&p));
        let mut b = Sim::new(generate_world(&p));
        for c in acceptance_commands() {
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
        let m = 1.0 / crate::VOXEL_M;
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

    /// Digging throws chips of what was there; digging or placing under water
    /// makes bubbles.
    #[test]
    fn digging_and_placing_emit_chips_and_bubbles() {
        let world = generate_world(&GenParams::acceptance());
        let lay = crate::gen::AcceptanceLayout::default();
        let mut fx = Effects::new();
        // a ball in the ground away from the water
        let ground = IVec3::new(4 * RES, lay.ground - 6 * RES, 4 * RES);
        fx.dig(&world, &EditShape::Sphere { center: ground, radius: 3.0 * RES as f32 });
        assert!(fx.emitters.iter().any(|e| e.kind == Kind::Debris && blocks_ray(e.material)));
        fx.begin_frame();
        assert!(fx.emitters.is_empty());
        fx.place(&world, &EditShape::Sphere { center: ground + IVec3::Y * 12 * RES, radius: 4.0 }, ids::PLANKS);
        assert!(fx.emitters.iter().any(|e| e.kind == Kind::Debris && e.material == ids::PLANKS));
        fx.begin_frame();
        // stone placed into the middle of the reservoir
        let (r0, r1) = lay.reservoir;
        let mid = (r0 + r1) / 2;
        let c = IVec3::new(mid.x, lay.reservoir_level - 3 * RES, mid.z);
        assert_eq!(world.material(c), ids::WATER, "the reservoir holds water");
        fx.place(&world, &EditShape::Sphere { center: c, radius: 1.5 * RES as f32 }, ids::STONE);
        assert!(fx.emitters.iter().any(|e| e.kind == Kind::Bubble && e.count > 0));
    }

    /// A natural fall that nothing disturbs throws spray up all along.
    #[test]
    fn a_natural_fall_throws_spray_up_all_along() {
        let p = crate::gen::GenParams { scene: crate::gen::Scene::Alpine, trees: false, bridge: false, ..Default::default() };
        let dm = crate::RES;
        let f = crate::river::falls(&p, p.size().x as f32 / dm as f32, 1e6)[0];
        let z = crate::river::stream_center_z(&p, f.x * dm as f32);
        let mut sim = Sim::new(World::new());
        sim.set_terrain(&p);
        let per = crate::world::CHUNK / dm;
        let around = |c: f32| (c as i32 - 40).div_euclid(per)..=(c as i32 + 40).div_euclid(per);
        sim.load_columns(around(f.x).flat_map(|x| around(z / dm as f32).map(move |z| (x, z))).collect());
        let mut fx = Effects::new();
        let mut rows = std::collections::BTreeSet::new();
        sim.watch(Vec3::new(f.x * dm as f32, f.under as f32 * dm as f32, z));
        for _ in 0..30 {
            sim.step();
            fx.begin_frame();
            fx.update(&mut sim);
            rows.extend(fx.emitters.iter().filter(|e| e.kind == Kind::Spray).map(|e| (e.pos.z / dm as f32).floor() as i32));
        }
        assert_eq!(sim.water.active_count(), 0, "nothing disturbs it");
        let feet: std::collections::BTreeSet<_> = sim.sight.chart.feet().iter().map(|f| (f.at.z / dm as f32).floor() as i32).collect();
        assert!(feet.len() > 40 && rows.len() * 10 > feet.len() * 9, "spray in {} of {} rows", rows.len(), feet.len());
    }
}
