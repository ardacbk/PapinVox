//! What storms, whirlwinds, slides and quakes throw into the air: cubes of
//! dust and leaves, snow, burning bits, and lightning as a chain of cubes.

use super::*;
use crate::nature::{Flash, Vortex};

/// Cubes of all the weather in one frame, at most: what is left of the
/// budget is for water, chips and fire.
const MOST: u32 = 5_000;
/// A whirlwind keeps so many a second in the air, and shows so high, metres.
const FUNNEL_PER_S: f32 = 9_000.0;
const FUNNEL_M: f32 = 75.0;
/// Further from the eye than this nothing is thrown up but whirlwinds.
const NEAR_M: f32 = 45.0;
/// Bodies looked at for dust in a frame.
const BODIES: usize = 48;

impl Effects {
    /// The air round `eye` (global cells) for a frame of `dt` seconds. Call
    /// it before [`Effects::update`].
    pub fn weather(&mut self, sim: &Sim, eye: Vec3, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        if sim.nature.still() && sim.nature.rain() <= 0.0 {
            return;
        }
        let before = self.budget_used;
        let dt = dt.min(0.1);
        for v in sim.nature.vortices(sim.tick) {
            self.funnel(sim, &v, eye, dt);
        }
        self.storm(sim, eye, dt);
        self.ruffled(sim, eye, dt);
        self.snowfall(sim, eye, dt);
        self.shaken_dust(sim, eye, dt);
        if self.budget_used - before < MOST {
            self.slides(sim, eye, dt);
        }
    }

    /// Lightning and burning bits of the last tick. Call it after each.
    pub fn strikes(&mut self, sim: &Sim) {
        for f in &sim.nature.flashes {
            self.lightning(f);
        }
        for &(from, to) in &sim.fire.brands {
            let way = to - from;
            let up = Vec3::Y * way.with_y(0.0).length() * 0.35;
            self.emit(Emitter {
                spread: Vec3::splat(2.0),
                vel: (way + up) * 0.6,
                jitter: 0.5 * dm(),
                size: BIG,
                life: (1.2, 2.2),
                ..Emitter::new(Kind::Spark, from, 5)
            });
        }
    }

    /// How hard faces of what is built are loaded, a cube to each.
    pub fn gauges(&mut self, loads: &[crate::strain::Loaded]) {
        for l in loads {
            let size = 3 + (l.usage.min(1.0) * 5.0) as u32;
            self.emit(Emitter { size, material: (l.usage * 200.0).min(255.0) as MaterialId, ..Emitter::new(Kind::Gauge, l.at, 1) });
        }
    }

    /// The dust and litter that go round with a whirlwind.
    fn funnel(&mut self, sim: &Sim, v: &Vortex, eye: Vec3, dt: f32) {
        let m = 1.0 / crate::VOXEL_M;
        let share = (v.speed / 45.0).min(1.3);
        if share < 0.05 || v.at.distance(eye) > 400.0 * m {
            return;
        }
        let ground = ground_under(sim, v.at);
        // over water it takes that up: a spout, white with spray
        let wet = is_water(sim.world.material((ground - Vec3::Y * 1.5).floor().as_ivec3()));
        if wet {
            let n = self.count(2_600.0 * share * dt);
            for _ in 0..12 {
                let turn = self.rng.f32() * std::f32::consts::TAU;
                let out = Vec3::new(turn.cos(), 0.0, turn.sin());
                let round = Vec3::new(-out.z, 0.0, out.x);
                self.emit(Emitter {
                    spread: Vec3::new(0.35 * v.radius, 0.3, 0.35 * v.radius) * m,
                    vel: (round * v.speed * 0.35 + Vec3::Y * v.speed * 0.2 + v.going) * m,
                    jitter: 1.5 * m,
                    up: 4.0 * m,
                    size: BIG,
                    life: (0.8, 2.0),
                    ..Emitter::new(Kind::Spray, ground + out * 0.8 * v.radius * m, n / 12)
                });
            }
        }
        // (how high it is seen, from the ground up as it touches down)
        let parts = 24;
        for k in 0..parts {
            let q = (k as f32 + self.rng.f32()) / parts as f32;
            let h = FUNNEL_M * q * q;
            let r = v.radius * (0.55 + h / 60.0);
            let n = self.count(FUNNEL_PER_S * share / parts as f32 * dt);
            // half of them start on the ring, wherever that is just now
            let turn = self.rng.f32() * std::f32::consts::TAU;
            let out = Vec3::new(turn.cos(), 0.0, turn.sin());
            let round = Vec3::new(-out.z, 0.0, out.x);
            let soil = self.soil(sim, ground + out * r * m);
            let size = if h > 12.0 { 11 } else { 4 + (self.rng.f32() * 5.0) as u32 };
            self.emit(Emitter {
                spread: Vec3::new(r * 0.45, 0.8 + 0.06 * h, r * 0.45) * m,
                vel: (round * v.speed * 0.8 + Vec3::Y * v.speed * 0.25 + v.going) * m,
                jitter: 2.0 * m,
                size,
                material: soil,
                life: (0.9, 2.4),
                ..Emitter::new(Kind::Dust, ground.with_y(ground.y + h * m) + out * r * m, n)
            });
        }
        // the cloud of debris at its foot
        let n = if wet { 0 } else { self.count(1_800.0 * share * dt) };
        let soil = self.soil(sim, ground);
        let r = v.radius * 1.5;
        self.emit(Emitter {
            spread: Vec3::new(r, 0.6, r) * m,
            vel: Vec3::Y * 2.5 * m,
            jitter: 3.0 * m,
            up: 5.0 * m,
            size: 3,
            material: soil,
            life: (0.8, 2.2),
            ..Emitter::new(Kind::Dust, ground + Vec3::Y * 0.8 * m, n)
        });
    }

    /// The colour of what lies on the ground at a place.
    fn soil(&mut self, sim: &Sim, at: Vec3) -> MaterialId {
        let p = at.floor().as_ivec3();
        let found = (-2..12).map(|k| sim.world.material(p - IVec3::Y * (k * BRICK / 4))).find(|&m| blocks_ray(m));
        match found {
            Some(ids::GRASS) if self.rng.f32() < 0.8 => ids::DIRT,
            Some(m) => m,
            None => ids::DIRT,
        }
    }

    /// Dust and leaves that a strong wind drives past the eye.
    fn storm(&mut self, sim: &Sim, eye: Vec3, dt: f32) {
        let m = 1.0 / crate::VOXEL_M;
        let wind = sim.nature.mean_wind(sim.tick);
        let speed = wind.length();
        if speed < 8.0 {
            return;
        }
        let much = ((speed - 8.0) / 20.0).min(1.5);
        // upwind of the eye, so that it comes by
        let r = 16.0;
        let at = eye - wind * 0.35 * m;
        for _ in 0..self.count(90.0 * much * dt) {
            let off = Vec3::new(self.rng.f32() - 0.5, 0.0, self.rng.f32() - 0.5) * 2.0 * r * m;
            let from = (at + off).with_y(eye.y + 3.0 * m);
            let Some(y) = first_ground(sim, from) else { continue };
            let from = from.with_y(y + 1.0);
            let material = sim.world.material((from - Vec3::Y * 1.5).floor().as_ivec3());
            if is_water(material) {
                // the crests are blown off the water
                self.emit(Emitter {
                    spread: Vec3::splat(6.0),
                    vel: wind * 0.7 * m,
                    up: 1.8 * m,
                    jitter: 0.8 * m,
                    size: SMALL,
                    life: (0.4, 1.0),
                    ..Emitter::new(Kind::Spray, from, 10)
                });
                continue;
            }
            let leafy = material == ids::GRASS || crate::material::is_foliage(material);
            let (kind, material, size) =
                if leafy && self.rng.f32() < 0.45 { (Kind::Leaf, ids::LEAVES, BIG) } else { (Kind::Dust, if leafy { ids::DIRT } else { material }, 1) };
            self.emit(Emitter {
                spread: Vec3::new(20.0, 2.0, 20.0),
                vel: (wind * 0.6 + Vec3::Y * 0.8) * m,
                jitter: 1.2 * m,
                up: 1.5 * m,
                size,
                material,
                life: (1.0, 2.6),
                ..Emitter::new(kind, from, if kind == Kind::Leaf { 1 } else { 5 })
            });
        }
    }

    /// Gusts beat on the water, and ground that shakes throws it about: rings
    /// that run into each other all over it.
    fn ruffled(&mut self, sim: &Sim, eye: Vec3, dt: f32) {
        let m = 1.0 / crate::VOXEL_M;
        let gale = ((sim.nature.mean_wind(sim.tick).length() - 8.0) / 30.0).clamp(0.0, 1.0);
        let shake = (sim.nature.shake(sim.tick).length() as f32 / 4.0).min(1.0);
        for (much, per_s, wide) in [(gale, 420.0, 0.35), (shake, 900.0, 0.22)] {
            for _ in 0..self.count(per_s * much * dt) {
                let turn = self.rng.f32() * std::f32::consts::TAU;
                let far = self.rng.f32().sqrt() * 12.0 * m;
                let radius = wide * (0.6 + 0.8 * self.rng.f32()) * m;
                let hard = 0.03 * much * (self.rng.f32() - 0.35);
                self.ripple(eye.x + turn.cos() * far, eye.z + turn.sin() * far, radius, hard);
            }
        }
    }

    /// Flakes of a snowfall round the eye.
    fn snowfall(&mut self, sim: &Sim, eye: Vec3, dt: f32) {
        let m = 1.0 / crate::VOXEL_M;
        let rate = sim.nature.snowfall(eye);
        if rate <= 0.0 {
            return;
        }
        let wind = sim.nature.mean_wind(sim.tick) * 0.7;
        let much = (rate / 0.004).clamp(0.3, 1.0);
        // (a gale takes them past the eye sooner, so there have to be more)
        for (r, each_s, life) in [(6.0, 7_000.0, 1.0), (20.0, 9_000.0, 2.2)] {
            let n = self.count(each_s * much * (0.35 + wind.length() / 16.0).min(1.0) * dt);
            let pos = eye - wind * 0.45 * life * m + Vec3::Y * 0.35 * r * m;
            // none start under a roof
            if covered(sim, pos) && r < 10.0 {
                continue;
            }
            self.emit(Emitter {
                spread: Vec3::new(r, 0.45 * r + 1.0, r) * m,
                vel: (wind + Vec3::NEG_Y * 1.6) * m,
                jitter: 0.5 * m,
                size: 1,
                material: ids::SNOW,
                life: (0.6 * life, 1.4 * life),
                ..Emitter::new(Kind::Dust, pos, n)
            });
        }
    }

    /// Grit falls from what is built and dust comes up from the ground while
    /// it shakes.
    fn shaken_dust(&mut self, sim: &Sim, eye: Vec3, dt: f32) {
        let m = 1.0 / crate::VOXEL_M;
        let shake = sim.nature.shake(sim.tick).length() as f32;
        if shake < 0.5 {
            return;
        }
        let much = (shake / 4.0).min(1.5);
        for _ in 0..self.count(110.0 * much * dt) {
            let off = Vec3::new(self.rng.f32() - 0.5, 0.0, self.rng.f32() - 0.5) * 24.0 * m;
            let from = eye + off;
            // a ceiling over it, else the ground under it
            let up = (0..40).map(|k| (from + Vec3::Y * (k * BRICK) as f32).floor().as_ivec3()).find(|&p| blocks_ray(sim.world.material(p)));
            if let Some(p) = up {
                let material = sim.world.material(p);
                if crate::material::is_foliage(material) {
                    // a crown that is shaken lets go of leaves
                    self.emit(Emitter {
                        material,
                        spread: Vec3::new(10.0, 2.0, 10.0),
                        vel: Vec3::NEG_Y * 0.6 * m,
                        jitter: 0.9 * m,
                        size: BIG,
                        life: (2.0, 5.0),
                        ..Emitter::new(Kind::Leaf, p.as_vec3() - Vec3::Y * 2.0, 1 + (3.0 * much) as u32)
                    });
                    continue;
                }
                let below = (1..=BRICK).map(|k| p - IVec3::Y * k).find(|&p| !blocks_ray(sim.world.material(p)));
                if let Some(q) = below {
                    self.emit(Emitter {
                        spread: Vec3::new(8.0, 0.0, 8.0),
                        jitter: 0.2 * m,
                        size: 1,
                        material,
                        life: (0.8, 1.6),
                        ..Emitter::new(Kind::Debris, q.as_vec3() + 0.5, 3)
                    });
                }
            } else if let Some(y) = first_ground(sim, from + Vec3::Y * 2.0 * m) {
                let at = from.with_y(y + 1.0);
                let material = self.soil(sim, at);
                self.emit(Emitter {
                    spread: Vec3::new(20.0, 1.0, 20.0),
                    jitter: 0.6 * m,
                    up: 1.2 * m,
                    size: 1,
                    material,
                    life: (0.7, 1.8),
                    ..Emitter::new(Kind::Dust, at, 4)
                });
            }
        }
    }

    /// Dust, or powder off the snow, over what slides.
    fn slides(&mut self, sim: &Sim, eye: Vec3, dt: f32) {
        let m = 1.0 / crate::VOXEL_M;
        let flowing = &sim.nature.flowing;
        let stride = flowing.len().div_ceil(BODIES).max(1);
        let first = self.rng.next_u32() as usize % stride;
        for &crate::nature::Clod { id, .. } in flowing.iter().skip(first).step_by(stride) {
            let Ok(i) = sim.bodies.binary_search_by_key(&id, |b| b.id) else { continue };
            let b = &sim.bodies[i];
            let (at, speed) = (b.com_world(), b.linvel.length());
            if speed < 0.7 || at.distance(eye) > 2.0 * NEAR_M * m {
                continue;
            }
            let (lo, hi) = b.world_aabb();
            let snow = b.solid_cells().next().is_some_and(|c| c.1 == ids::SNOW);
            let n = self.count((speed / 5.0).min(1.5) * stride as f32 * if snow { 260.0 } else { 110.0 } * dt);
            self.emit(Emitter {
                spread: (hi - lo) * 0.6,
                vel: b.linvel * 0.7 * m,
                jitter: 1.0 * m,
                up: if snow { 3.5 } else { 1.8 } * m,
                size: if snow { 6 } else { 3 },
                material: if snow { ids::SNOW } else { ids::DIRT },
                life: (0.8, if snow { 3.2 } else { 2.0 }),
                ..Emitter::new(Kind::Dust, at, n)
            });
        }
    }

    /// A chain of glowing cubes from the clouds to what was struck, with
    /// branches that end in the air.
    fn lightning(&mut self, f: &Flash) {
        let mut rng = Rng::new(u64::from(f.seed));
        let m = 1.0 / crate::VOXEL_M;
        let mut path = vec![f.from, f.at];
        // halve it again and again, and each half goes a little astray
        let mut off = f.from.distance(f.at) * 0.13;
        while path.windows(2).any(|w| w[0].distance(w[1]) > 2.0 * m) {
            path = path.windows(2).flat_map(|w| [w[0], (w[0] + w[1]) * 0.5 + stray(&mut rng) * off]).chain([f.at]).collect();
            off *= 0.52;
        }
        let life = (0.10, 0.24);
        let last = path.len() - 1;
        // (as many forks however long it is, or it would be all twigs)
        let mut forks = FORKS;
        for (i, w) in path.windows(2).enumerate() {
            self.bolt(w[0], w[1], if i * 4 > last * 3 { 5 } else { 8 }, life);
            if forks > 0 && rng.f32() < 0.8 * FORKS as f32 / last as f32 && i * 5 < last * 4 {
                forks -= 1;
                let (mut p, mut way) = (w[1], (w[1] - w[0]).normalize_or(Vec3::NEG_Y) + stray(&mut rng) * 0.9);
                for k in 0..5 + (rng.f32() * 9.0) as u32 {
                    let q = p + (way + stray(&mut rng) * 0.6).normalize_or(Vec3::NEG_Y) * 2.4 * m;
                    self.bolt(p, q, if k < 4 { 4 } else { 3 }, (0.06, 0.15));
                    (p, way) = (q, (way + Vec3::NEG_Y * 0.1).normalize_or(Vec3::NEG_Y));
                }
            }
        }
        if !f.grounded {
            self.emit(Emitter { vel: Vec3::Y * 2.0 * m, jitter: 6.0 * m, size: BIG, life: (0.4, 1.4), ..Emitter::new(Kind::Spark, f.at, 90) });
        }
    }

    /// Cubes side by side from `a` to `b`.
    fn bolt(&mut self, a: Vec3, b: Vec3, size: u32, life: (f32, f32)) {
        let n = (a.distance(b) / (2 * size) as f32).ceil().max(1.0);
        self.emit(Emitter { vel: b - a, up: 1.0 / n, size, life, ..Emitter::new(Kind::Bolt, a, n as u32) });
    }
}

/// The most forks of a flash of lightning.
const FORKS: u32 = 12;

/// A way to stray, up to a unit long.
fn stray(rng: &mut Rng) -> Vec3 {
    Vec3::new(rng.f32() - 0.5, (rng.f32() - 0.5) * 0.5, rng.f32() - 0.5) * 2.0
}

/// The first thing under a place, no more than 8 m down: its top, cells.
fn first_ground(sim: &Sim, from: Vec3) -> Option<f32> {
    let p = from.floor().as_ivec3();
    if blocks_ray(sim.world.material(p)) {
        return None;
    }
    let step = BRICK / 4;
    let hit = (1..8 * 10 * 4).map(|k| p.y - k * step).find(|&y| {
        let m = sim.world.material(p.with_y(y));
        blocks_ray(m) || is_water(m)
    })?;
    (hit..=hit + step)
        .rev()
        .find(|&y| {
            let m = sim.world.material(p.with_y(y));
            blocks_ray(m) || is_water(m)
        })
        .map(|y| y as f32)
}

/// Where the ground is under (or over) the foot of a whirlwind.
fn ground_under(sim: &Sim, at: Vec3) -> Vec3 {
    let m = 1.0 / crate::VOXEL_M;
    [2.0, 8.0, 16.0].iter().find_map(|h| first_ground(sim, at + Vec3::Y * *h * m)).map_or(at, |y| at.with_y(y + 1.0))
}

fn covered(sim: &Sim, at: Vec3) -> bool {
    (0..60).any(|k| blocks_ray(sim.world.material((at + Vec3::Y * (k * BRICK) as f32).floor().as_ivec3())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nature::Event;
    use crate::sim::{Command, TICK_HZ};

    fn meadow() -> Sim {
        let mut w = World::with_chunks(IVec3::new(8, 6, 8));
        w.fill_box(IVec3::ZERO, IVec3::new(256, 32, 256), ids::GRASS);
        Sim::new(w)
    }

    /// Nothing is thrown up on a calm day, and a whirlwind leaves room in
    /// the budget for the rest.
    #[test]
    fn the_air_is_clear_until_it_blows() {
        let mut sim = meadow();
        let mut fx = Effects::new();
        let eye = Vec3::new(128.0, 60.0, 128.0);
        sim.step();
        fx.weather(&sim, eye, 1.0 / 60.0);
        assert!(fx.emitters.is_empty());
        sim.submit(Command::Nature(Event::Tornado { at: IVec3::new(128, 32, 128), going: Vec3::ZERO, speed: 60.0, radius: 6.0, seconds: 30.0 }));
        sim.submit(Command::Nature(Event::Wind { toward: Vec3::X * 25.0, ramp: 0.0 }));
        let mut dust = 0;
        for _ in 0..6 * TICK_HZ {
            sim.step();
            fx.begin_frame();
            fx.weather(&sim, eye, 1.0 / 60.0);
            let n: u32 = fx.emitters.iter().map(|e| e.count).sum();
            assert!(n < MAX_NEW_PER_FRAME / 2, "{n} cubes in a frame");
            dust += fx.emitters.iter().filter(|e| e.kind == Kind::Dust).map(|e| e.count).sum::<u32>();
        }
        assert!(dust > 20_000, "{dust}");
    }

    #[test]
    fn a_bolt_goes_all_the_way() {
        for seed in 0..40 {
            let mut fx = Effects::new();
            let f = Flash { from: Vec3::new(500.0, 12_000.0, 0.0), at: Vec3::new(0.0, 100.0, 0.0), grounded: true, seed };
            fx.lightning(&f);
            let main: Vec<_> = fx.emitters.iter().filter(|e| e.kind == Kind::Bolt).collect();
            assert_eq!(main[0].pos, f.from);
            assert!(main.iter().any(|e| (e.pos + e.vel).distance(f.at) < 1e-2));
            let cubes: u32 = main.iter().map(|e| e.count).sum();
            assert!((400..6000).contains(&cubes), "seed {seed}: {cubes}");
        }
    }
}
