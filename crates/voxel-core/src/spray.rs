//! Spray and foam, for the eye only: small voxel particles thrown off falling
//! water, fast surface flow and bodies splashing in. Read from the simulation
//! after its ticks and never fed back, so they are not part of the state, the
//! digest or checkpoints, and may differ between runs.

use crate::body::cell_m;
use crate::material::{blocks_ray, ids};
use crate::rng::Rng;
use crate::sim::Sim;
use glam::{IVec3, Vec2, Vec3};
use std::f32::consts::TAU;

/// Live particle cap; new ones replace random old ones beyond it.
pub const MAX_PARTICLES: usize = 24_000;
/// New particles per water step at most.
const MAX_NEW_PER_STEP: usize = 1_500;
/// Ripple impacts handed to the renderer per update.
pub const MAX_IMPACTS: usize = 64;
/// A splashing body throws at most this many.
const MAX_SPLASH: usize = 400;

#[derive(Clone, Copy, Debug)]
pub struct Particle {
    /// Cells (global).
    pub pos: Vec3,
    /// Cells per second.
    pub vel: Vec3,
    /// Seconds left.
    pub life: f32,
    /// Foam floats on the surface and drifts; spray flies ballistically.
    pub foam: bool,
    /// Brightness variation, 0..1.
    pub shade: f32,
    cell: IVec3,
}

#[derive(Clone, Debug, Default)]
pub struct SprayStats {
    pub emitted: u64,
    pub live: usize,
    pub update_us_last: u64,
    pub update_us_max: u64,
}

pub struct Spray {
    pub parts: Vec<Particle>,
    /// Surface ripple impacts of the last update, for the renderer: x, z
    /// (global cells), radius (cells), strength (pushes the surface down).
    /// Large ones first, at most [`MAX_IMPACTS`].
    pub impacts: Vec<[f32; 4]>,
    small: Vec<[f32; 4]>,
    pub stats: SprayStats,
    rng: Rng,
    last_step: u64,
    /// Body id → submerged fraction at the last update.
    wet: Vec<(u64, f32)>,
    frame: u32,
}

impl Default for Spray {
    fn default() -> Self {
        Self::new()
    }
}

impl Spray {
    pub fn new() -> Self {
        Self {
            parts: Vec::new(),
            impacts: Vec::new(),
            small: Vec::new(),
            stats: SprayStats::default(),
            rng: Rng::new(0x5EA_5BA7),
            last_step: 0,
            wet: Vec::new(),
            frame: 0,
        }
    }

    fn push(&mut self, pos: Vec3, vel: Vec3, life: f32, foam: bool) {
        let p = Particle { pos, vel, life, foam, shade: self.rng.f32(), cell: pos.floor().as_ivec3() };
        self.stats.emitted += 1;
        if self.parts.len() < MAX_PARTICLES {
            self.parts.push(p);
        } else {
            let i = (self.rng.next_u32() as usize) % self.parts.len();
            self.parts[i] = p;
        }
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

    /// Whole particles for an expected count `x` (random rounding).
    fn count(&mut self, x: f32) -> usize {
        (x + self.rng.f32()).floor().max(0.0) as usize
    }

    /// Emit from the latest water step and from splashing bodies, then move
    /// every particle by `dt` seconds.
    pub fn update(&mut self, sim: &mut Sim, dt: f32) {
        let t = std::time::Instant::now();
        self.impacts.clear();
        self.small.clear();
        if sim.water.stats.steps != self.last_step {
            self.last_step = sim.water.stats.steps;
            self.emit_water(sim);
        }
        self.emit_bodies(sim);
        self.advance(sim, dt);
        let room = MAX_IMPACTS.saturating_sub(self.impacts.len());
        self.impacts.extend(self.small.drain(..).take(room));
        self.frame = self.frame.wrapping_add(1);
        self.stats.live = self.parts.len();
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
        let start = self.stats.emitted;
        for (w, f) in flow {
            if (self.stats.emitted - start) as usize >= MAX_NEW_PER_STEP {
                break;
            }
            let base = (w * s).as_vec3();
            let here = water.vol(w);
            if here == 0 {
                continue;
            }
            let top = (w.y as f32 + water.fill_height(world, w).clamp(0.0, 1.0)) * sf;
            let fall = -f.y;
            if fall > 24 {
                let below = w - IVec3::Y;
                let room = water.cap(world, below) as i32 - water.vol(below) as i32;
                if room < 32 {
                    // falling water lands here: droplets up and out, foam on top
                    let strength = (fall as f32 / 512.0).sqrt().min(1.5);
                    self.ripple(base.x + sf * 0.5, base.z + sf * 0.5, sf, 0.12 * strength);
                    let n = self.count(fall as f32 / 96.0).min(10);
                    for _ in 0..n {
                        let a = self.rng.f32() * TAU;
                        let hs = 0.3 + 0.9 * self.rng.f32();
                        let up = (1.0 + 2.0 * self.rng.f32()) * strength;
                        let pos = Vec3::new(base.x + self.rng.f32() * sf, top + 0.5, base.z + self.rng.f32() * sf);
                        self.push(pos, Vec3::new(a.cos() * hs, up, a.sin() * hs) / cm, 2.5, false);
                    }
                    for _ in 0..n / 2 {
                        let pos = Vec3::new(base.x + self.rng.f32() * sf, top + 0.5, base.z + self.rng.f32() * sf);
                        let life = 2.0 + 3.0 * self.rng.f32();
                        self.push(pos, Vec3::ZERO, life, true);
                    }
                } else if self.rng.f32() < fall as f32 / 1024.0 {
                    // free fall: drops peel off the falling sheet
                    let pos = base + Vec3::new(self.rng.f32(), self.rng.f32(), self.rng.f32()) * sf;
                    let a = self.rng.f32() * TAU;
                    let hs = 0.3 * self.rng.f32();
                    let down = -0.5 - 1.5 * self.rng.f32();
                    self.push(pos, Vec3::new(a.cos() * hs, down, a.sin() * hs) / cm, 1.5, false);
                }
            }
            // fast flow along the surface: foam, and some spray where fastest
            let hv = Vec2::new(f.x as f32, f.z as f32) * unit_ms;
            let speed = hv.length();
            if speed > 0.25 && water.vol(w + IVec3::Y) == 0 {
                let dir = hv / speed;
                if self.rng.f32() < ((speed - 0.25) * 0.6).min(0.8) {
                    let pos = Vec3::new(base.x + self.rng.f32() * sf, top + 0.5, base.z + self.rng.f32() * sf);
                    let life = 2.0 + 3.0 * self.rng.f32();
                    self.push(pos, Vec3::new(hv.x, 0.0, hv.y) / cm, life, true);
                }
                if speed > 0.7 && self.rng.f32() < (speed - 0.7) * 0.15 {
                    let pos = Vec3::new(base.x + self.rng.f32() * sf, top + 0.5, base.z + self.rng.f32() * sf);
                    let up = 0.6 + 0.8 * self.rng.f32();
                    self.push(pos, Vec3::new(dir.x * speed, up, dir.y * speed) / cm, 2.0, false);
                }
            }
        }
    }

    /// A body entering the water fast throws a ring of spray.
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
                continue;
            }
            let (lo, hi) = b.world_aabb();
            let c = (lo + hi) * 0.5;
            let ext = ((hi - lo) * 0.5).max(Vec3::splat(1.0));
            // the surface: first non-water cell above the body's centre
            let mut p = c.floor().as_ivec3();
            let mut k = 0;
            while sim.world.material(p) == ids::WATER && k < 64 * crate::res() {
                p.y += 1;
                k += 1;
            }
            let n = self.count((rise * 20.0).min(1.0) * speed.min(6.0) * 60.0).min(MAX_SPLASH);
            // rings start from a few points across the footprint, so a long
            // plank makes interfering rings rather than one big bowl
            let r10 = crate::res() as f32; // 10 cm in cells
            let radius = (ext.x.min(ext.z) * 0.5).clamp(2.0 * r10, 6.0 * r10);
            let strength = 0.08 * speed.min(6.0) * (rise * 10.0).min(1.0);
            for _ in 0..8 {
                if self.impacts.len() >= MAX_IMPACTS {
                    break;
                }
                let (u, v) = (self.rng.f32() * 2.0 - 1.0, self.rng.f32() * 2.0 - 1.0);
                self.impacts.push([c.x + u * ext.x, c.z + v * ext.z, radius, strength]);
            }
            for _ in 0..n {
                let a = self.rng.f32() * TAU;
                let r = 0.6 + 0.5 * self.rng.f32();
                let pos = Vec3::new(c.x + a.cos() * ext.x * r, p.y as f32 + 0.5, c.z + a.sin() * ext.z * r);
                let up = speed * (0.4 + 0.5 * self.rng.f32());
                let out = speed * (0.2 + 0.3 * self.rng.f32());
                self.push(pos, Vec3::new(a.cos() * out, up, a.sin() * out) / cm, 2.5, false);
            }
        }
        self.wet = wet;
    }

    fn advance(&mut self, sim: &mut Sim, dt: f32) {
        let cm = cell_m();
        let g = 9.81 / cm;
        let drag = (0.4 * dt).min(0.5);
        let (world, water) = (&sim.world, &mut sim.water);
        let mut drops = vec![];
        let mut i = 0;
        while i < self.parts.len() {
            let tick = (i as u32).wrapping_add(self.frame);
            let p = &mut self.parts[i];
            p.life -= dt;
            let mut dead = p.life <= 0.0;
            if !dead && !p.foam {
                p.vel.y -= g * dt;
                p.vel *= 1.0 - drag;
                p.pos += p.vel * dt;
                let c = p.pos.floor().as_ivec3();
                if c != p.cell {
                    p.cell = c;
                    let m = world.material(c);
                    if m == ids::WATER {
                        drops.push(p.pos);
                        // back into the water: some of it stays as foam
                        if p.vel.y < 0.0 && (tick % 10) < 3 {
                            p.foam = true;
                            p.vel = Vec3::new(p.vel.x, 0.0, p.vel.z) * 0.2;
                            p.life = 1.5 + 2.0 * p.shade;
                        } else {
                            dead = true;
                        }
                    } else if blocks_ray(m) {
                        dead = true;
                    }
                }
            } else if !dead {
                // foam floats at the surface and drifts with the water
                if tick.is_multiple_of(6) {
                    let (fill, v) = water.sample(world, p.pos - Vec3::Y);
                    if fill > 0.0 {
                        p.vel = Vec3::new(v.x, 0.0, v.z) / cm;
                    }
                }
                p.pos.x += p.vel.x * dt;
                p.pos.z += p.vel.z * dt;
                let c = p.pos.floor().as_ivec3();
                if c != p.cell || tick % 6 == 3 {
                    p.cell = c;
                    let m = world.material(c);
                    if m == ids::WATER {
                        p.pos.y += 1.0; // rise to the top
                    } else if blocks_ray(m) {
                        dead = true;
                    } else if world.material(c - IVec3::Y) != ids::WATER {
                        // the water ran out from under it: it drops
                        p.foam = false;
                        p.vel = Vec3::new(p.vel.x, 0.0, p.vel.z);
                    }
                }
            }
            if dead {
                self.parts.swap_remove(i);
            } else {
                i += 1;
            }
        }
        // drops falling back in ring the surface
        let r = crate::res() as f32; // 10 cm
        for d in drops {
            self.ripple(d.x, d.z, r, 0.02);
        }
    }

    /// Render instances: a cube of `size` cells snapped to a grid of that
    /// size (voxel look), packed as centre and `size * 8 + kind * 4 + shade`
    /// (kind 0 = spray, 1 = foam; shade 0..1). Drops are 2.5-5 cm, foam
    /// clumps about 5 cm, never smaller than one cell.
    pub fn instances(&self) -> Vec<[f32; 4]> {
        let big = (crate::res() / 2).max(1) as f32;
        self.parts
            .iter()
            .map(|p| {
                let size = if p.foam || p.shade > 0.6 { big } else { 1.0 };
                let c = (p.pos / size).floor() * size + Vec3::splat(size * 0.5);
                [c.x, c.y, c.z, size * 8.0 + if p.foam { 4.0 } else { 0.0 } + p.shade.min(0.999)]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_world, GenParams};
    use crate::scenario::{acceptance_commands, OPEN_TICK};

    /// Opening the acceptance dam makes water fall into the channel and run
    /// fast: spray and foam appear, stay under the cap, and the water itself
    /// is untouched by them (same digest with and without particles).
    #[test]
    fn spray_follows_the_flow_and_changes_nothing() {
        let p = GenParams::acceptance(1);
        let mut a = Sim::new(generate_world(&p));
        let mut b = Sim::new(generate_world(&p));
        for c in acceptance_commands(1) {
            a.submit_timed(c.clone());
            b.submit_timed(c);
        }
        let mut spray = Spray::new();
        let mut peak = 0;
        let mut foam_peak = 0;
        while a.tick < OPEN_TICK + 300 {
            a.step();
            b.step();
            spray.update(&mut a, 1.0 / 60.0);
            peak = peak.max(spray.parts.len());
            foam_peak = foam_peak.max(spray.parts.iter().filter(|p| p.foam).count());
            if a.tick == OPEN_TICK {
                assert_eq!(spray.stats.emitted, 0, "still water throws nothing");
            }
        }
        println!("spray: emitted {}, peak live {peak} (foam {foam_peak}), update max {} us", spray.stats.emitted, spray.stats.update_us_max);
        assert!(spray.stats.emitted > 100, "flowing water should throw spray");
        assert!(foam_peak > 0, "fast flow should leave foam");
        assert!(peak <= MAX_PARTICLES);
        assert!(spray.impacts.len() <= MAX_IMPACTS);
        assert_eq!(a.digest(), b.digest(), "particles must not touch the simulation");
        assert!(spray.instances().iter().all(|i| i[3] >= 8.0 && i[3] < 8.0 * (crate::res() as f32 + 1.0)));
    }
}
