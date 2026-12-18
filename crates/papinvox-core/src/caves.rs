//! Natural caves: winding tunnels two to three metres across through the
//! rock under the ground, which open here and there in a hillside. Shapes
//! are in 10 cm units, so the caves are the same at every voxel size.
//!
//! A tunnel runs where two smooth noise fields are both near zero; a finer
//! third field roughs its walls. Tunnels keep two metres of rock over them
//! and narrow to nothing as they near it, except where a mouth lets them
//! break through; they lie only under land three metres or more over the
//! water and narrow to nothing as it falls, so no lake or stream meets one;
//! and they lie under some stretches of land and not others. Their floors
//! are strewn with gravel, with moss near the mouths.
//!
//! The fields are sampled on a lattice 40 cm apart fixed in the world and
//! blended between the samples. A blend stays between its samples, so a
//! block of the lattice whose samples all keep a field's sign past a
//! tunnel's radius holds no cave: most of the rock is passed over at the
//! cost of a few samples, and only the cells round a tunnel are looked at.

use crate::gen::GenParams;
use crate::material::ids::{GRAVEL, MOSS, WATER};
use crate::rng::{fbm, hash2, value_noise, value_noise3};
use crate::world::{Brick, Chunk, AIR, BRICK, CELLS_PER_BRICK, CHUNK};
use glam::IVec3;

/// Tenths of a metre per unit of the tunnel fields.
const SCALE: f32 = 110.0;
/// Vertical squeeze of the fields (over 1, tunnels run more level than
/// steep; at 1 they are round and as tall as they are wide).
const SQUASH: f32 = 1.0;
/// A tunnel's squared radius, in field units.
const R2: f32 = 0.0042;
/// Amplitude of the wall roughness, in field units, and its size in 10 cm.
const ROUGH: f32 = 0.014;
const ROUGH_DM: f32 = 12.0;
/// Rock left over a tunnel, and the depth over which it narrows to nothing
/// above that, in 10 cm.
const COVER: f32 = 20.0;
const THIN: f32 = 14.0;
/// The deepest a tunnel goes under the ground, in 10 cm.
const DEEPEST: f32 = 110.0;
/// The ground over the water under which tunnels start, and under which
/// they are full width, in 10 cm.
const DRY: (f32, f32) = (30.0, 60.0);
/// Spacing of the field samples, in 10 cm.
const LATTICE: i32 = 4;

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The caves of one landscape.
#[derive(Clone, Copy, Debug)]
pub struct Caves {
    seed: u32,
    res: i32,
    /// The lowest cell a tunnel opens.
    low: i32,
    /// The water's surface, in cells.
    water: i32,
    /// Cells between field samples.
    step: i32,
}

impl Caves {
    /// The caves of `p`, None where it has none.
    pub fn new(p: &GenParams) -> Option<Self> {
        p.caves.then(|| Self { seed: p.seed ^ 0xCA7E_5EED, res: p.res, low: 10 * p.res, water: p.wl(), step: (LATTICE * p.res).min(CHUNK) })
    }

    /// How much cave the land at cell column (`x`, `z`) has, 0 to 1: about
    /// one stretch of land in four has some.
    pub fn region(&self, x: i32, z: i32) -> f32 {
        let r = self.res as f32;
        smoothstep(0.50, 0.58, fbm(self.seed ^ 0x51, x as f32 / r / 480.0, z as f32 / r / 480.0, 2))
    }

    /// How far a mouth opens at cell column (`x`, `z`), 0 to 1.
    fn mouth(&self, x: i32, z: i32) -> f32 {
        let r = self.res as f32;
        smoothstep(0.66, 0.76, value_noise(self.seed ^ 0x77, x as f32 / r / 140.0, z as f32 / r / 140.0))
    }

    /// The two tunnel fields at lattice point `q` (cells `q * step`).
    fn sample(&self, q: IVec3) -> (f32, f32) {
        let c = (q * self.step).as_vec3() / self.res as f32;
        let f = c / SCALE;
        let a = value_noise3(self.seed ^ 0xA1, f.x, f.y * SQUASH, f.z) - 0.5;
        let b = value_noise3(self.seed ^ 0xB2, f.x, f.y * SQUASH, f.z) - 0.5;
        let g = c / ROUGH_DM;
        let k = (value_noise3(self.seed ^ 0xC3, g.x, g.y, g.z) - 0.5) * 2.0 * ROUGH;
        (a + k, b - 0.7 * k)
    }

    /// How dry the land is under ground `ground` (cells), 0 to 1.
    fn dry(&self, ground: i32) -> f32 {
        smoothstep(DRY.0, DRY.1, (ground - self.water) as f32 / self.res as f32)
    }

    /// The squared radius of a tunnel `depth` (10 cm) under the ground.
    fn width(depth: f32, region: f32, mouth: f32) -> f32 {
        let cover = COVER - mouth * (COVER + 10.0);
        R2 * region * smoothstep(cover, cover + THIN, depth) * (1.0 - smoothstep(DEEPEST - 25.0, DEEPEST, depth))
    }

    /// The lowest chunk row of chunk column (`cx`, `cz`) that may hold cave,
    /// over ground no lower than `ground` cells; None where it has none.
    pub fn lowest(&self, cx: i32, cz: i32, ground: i32) -> Option<i32> {
        let o = IVec3::new(cx, 0, cz) * CHUNK + IVec3::splat(BRICK / 2);
        let any = (0..16).any(|i| self.region(o.x + (i % 4) * BRICK, o.z + (i / 4) * BRICK) > 0.0);
        let low = (ground - (DEEPEST * self.res as f32) as i32).max(self.low);
        (any && ground > self.water).then(|| low.div_euclid(CHUNK))
    }

    /// Carves the caves out of chunk `c`, under the ground `ground(lx, lz)`
    /// (the first air cell over each of its cell columns). Bricks the caves
    /// leave as they were are not touched.
    pub fn carve(&self, c: IVec3, ground: impl Fn(i32, i32) -> i32, chunk: &mut Chunk) {
        let o = c * CHUNK;
        if o.y + CHUNK < self.low || (chunk.is_collapsed() && matches!(chunk.brick(0), Brick::Empty)) {
            return;
        }
        // the land over each brick column: cave, mouth, ground heights
        let mut land = [(0.0, 0.0, i32::MAX, i32::MIN); 16];
        for (i, l) in land.iter_mut().enumerate() {
            let (bx, bz) = (i as i32 % 4 * BRICK, i as i32 / 4 * BRICK);
            l.0 = self.region(o.x + bx + BRICK / 2, o.z + bz + BRICK / 2);
            if l.0 <= 0.0 {
                continue;
            }
            l.1 = self.mouth(o.x + bx + BRICK / 2, o.z + bz + BRICK / 2);
            for lz in 0..BRICK {
                for lx in 0..BRICK {
                    let g = ground(bx + lx, bz + lz);
                    l.2 = l.2.min(g);
                    l.3 = l.3.max(g);
                }
            }
        }
        let r = self.res as f32;
        // the widest a tunnel gets in the chunk (and the row over it)
        let widest = land
            .iter()
            .filter(|l| l.0 > 0.0)
            .map(|&(region, mouth, lo, hi)| {
                let (shallow, deep) = ((lo - o.y - CHUNK - 1) as f32 / r, (hi - o.y) as f32 / r);
                if deep <= 0.0 || shallow >= DEEPEST || self.dry(hi) <= 0.0 {
                    return 0.0;
                }
                let at = deep.min(DEEPEST - 25.0).max(shallow);
                Self::width(at, region, mouth).max(Self::width(deep, region, mouth))
            })
            .fold(0.0, f32::max);
        if widest <= 0.0 {
            return;
        }
        let rw = widest.sqrt();
        // the field samples over the chunk and the row of cells over it
        let s = self.step;
        let n = CHUNK / s;
        let side = (n + 1) as usize;
        let base = o.div_euclid(IVec3::splat(s));
        let mut field = vec![(0.0, 0.0); side * side * side];
        for (i, f) in field.iter_mut().enumerate() {
            *f = self.sample(base + IVec3::new((i % side) as i32, (i / side % side) as i32, (i / side / side) as i32));
        }
        let at = |q: IVec3| field[q.x as usize + side * (q.y as usize + side * q.z as usize)];
        let clear = |q: IVec3| {
            let (mut a_lo, mut a_hi, mut b_lo, mut b_hi) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            for k in 0..8 {
                let (a, b) = at(q + IVec3::new(k & 1, (k >> 1) & 1, k >> 2));
                (a_lo, a_hi, b_lo, b_hi) = (a_lo.min(a), a_hi.max(a), b_lo.min(b), b_hi.max(b));
            }
            a_lo > rw || a_hi < -rw || b_lo > rw || b_hi < -rw
        };
        // open cells, a row more than the chunk for the floor of its top
        const H: usize = CHUNK as usize + 1;
        let mut open: Option<Vec<bool>> = None;
        let idx = |l: IVec3| l.x as usize + CHUNK as usize * (l.y as usize + H * l.z as usize);
        let lerp = |u: (f32, f32), v: (f32, f32), t: f32| (u.0 + (v.0 - u.0) * t, u.1 + (v.1 - u.1) * t);
        for qz in 0..n {
            for qy in 0..n {
                for qx in 0..n {
                    let q = IVec3::new(qx, qy, qz);
                    if clear(q) {
                        continue;
                    }
                    let top = if qy == n - 1 { s } else { s - 1 };
                    for lz in 0..s {
                        for lx in 0..s {
                            let l = q * s + IVec3::new(lx, 0, lz);
                            let (region, mouth, _, _) = land[(l.x / BRICK + 4 * (l.z / BRICK)) as usize];
                            if region <= 0.0 {
                                continue;
                            }
                            let g = ground(l.x, l.z);
                            let dry = self.dry(g);
                            if dry <= 0.0 {
                                continue;
                            }
                            let (tx, tz) = (lx as f32 / s as f32, lz as f32 / s as f32);
                            let plane = |dy: i32| {
                                let row = |dz: i32| lerp(at(q + IVec3::new(0, dy, dz)), at(q + IVec3::new(1, dy, dz)), tx);
                                lerp(row(0), row(1), tz)
                            };
                            let (p0, p1) = (plane(0), plane(1));
                            for ly in 0..=top {
                                let y = o.y + q.y * s + ly;
                                if y < self.low || y >= g {
                                    continue;
                                }
                                let w = dry * Self::width((g - y) as f32 / r, region, mouth);
                                let (a, b) = lerp(p0, p1, ly as f32 / s as f32);
                                if a * a + b * b < w {
                                    open.get_or_insert_with(|| vec![false; CHUNK as usize * H * CHUNK as usize])[idx(l + IVec3::Y * ly)] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let Some(open) = open else { return };
        for slot in 0..64 {
            let b0 = IVec3::new(slot % 4, slot / 4 % 4, slot / 16) * BRICK;
            let any = (0..CELLS_PER_BRICK as i32).any(|k| {
                let l = b0 + IVec3::new(k % BRICK, k / BRICK % BRICK, k / BRICK / BRICK);
                open[idx(l)] || open[idx(l + IVec3::Y)]
            });
            if !any {
                continue;
            }
            let brick = chunk.brick(slot as usize);
            let mut cells = Box::new([AIR; CELLS_PER_BRICK]);
            for (i, m) in cells.iter_mut().enumerate() {
                *m = brick.get(i);
            }
            let mut changed = false;
            for (k, m) in cells.iter_mut().enumerate() {
                let l = b0 + IVec3::new(k as i32 % BRICK, k as i32 / BRICK % BRICK, k as i32 / BRICK / BRICK);
                if *m == AIR || *m == WATER {
                    continue;
                }
                if open[idx(l)] {
                    *m = AIR;
                    changed = true;
                } else if open[idx(l + IVec3::Y)] {
                    // the floor: gravel, and moss where daylight reaches
                    let p = o + l;
                    let h = hash2(self.seed ^ 0xF1, p.x, p.z ^ (p.y << 12)) % 8;
                    let shallow = ((ground(l.x, l.z) - p.y) as f32 / r) < 45.0;
                    let floor = if shallow && h < 3 {
                        MOSS
                    } else if h < 6 {
                        GRAVEL
                    } else {
                        *m
                    };
                    changed |= floor != *m;
                    *m = floor;
                }
            }
            if changed {
                let mut b = Brick::Mixed(cells);
                b.compact();
                *chunk.brick_mut(slot as usize) = b;
            }
        }
    }

    /// Whether cell `p` is open under ground `ground`, from the fields alone
    /// (no block passed over): what [`Caves::carve`] must agree with.
    #[cfg(test)]
    fn open_at(&self, p: IVec3, ground: i32) -> bool {
        if p.y < self.low || p.y >= ground {
            return false;
        }
        let s = self.step;
        let q = p.div_euclid(IVec3::splat(s));
        let t = (p - q * s).as_vec3() / s as f32;
        let lerp = |u: (f32, f32), v: (f32, f32), t: f32| (u.0 + (v.0 - u.0) * t, u.1 + (v.1 - u.1) * t);
        let plane = |dy: i32| {
            let row = |dz: i32| lerp(self.sample(q + IVec3::new(0, dy, dz)), self.sample(q + IVec3::new(1, dy, dz)), t.x);
            lerp(row(0), row(1), t.z)
        };
        let (a, b) = lerp(plane(0), plane(1), t.y);
        let k = p.div_euclid(IVec3::splat(BRICK)) * BRICK + IVec3::splat(BRICK / 2);
        let w = self.dry(ground) * Self::width((ground - p.y) as f32 / self.res as f32, self.region(k.x, k.z), self.mouth(k.x, k.z));
        a * a + b * b < w
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::STONE;

    fn caves(res: i32) -> (GenParams, Caves) {
        let p = GenParams { caves: true, ..GenParams::at_res(res) };
        let c = Caves::new(&p).unwrap();
        (p, c)
    }

    fn cave_land(c: &Caves, res: i32) -> IVec3 {
        let at = (0..900).map(|i| IVec3::new((i % 30) * 64 * res, 0, (i / 30) * 64 * res)).find(|p| c.region(p.x, p.z) > 0.99);
        at.expect("cave land").div_euclid(IVec3::splat(CHUNK))
    }

    /// Tunnels are carved out of the rock of a cave region under high
    /// ground, and gravel lies on their floors; under low ground, by the
    /// water, or away from any region nothing is touched, and a world
    /// without caves has none.
    #[test]
    fn tunnels_wind_through_the_rock_under_high_ground() {
        let (p, c) = caves(1);
        let at = cave_land(&c, 1);
        let ground = p.wl() + 120;
        let (mut open, mut floor) = (0, 0);
        for cz in 0..8 {
            for cy in 0..8 {
                for cx in 0..8 {
                    let k = IVec3::new(at.x + cx, cy + 2, at.z + cz);
                    let mut ch = Chunk::uniform(STONE);
                    c.carve(k, |_, _| ground, &mut ch);
                    for i in 0..CHUNK * CHUNK * CHUNK {
                        let l = IVec3::new(i % CHUNK, i / CHUNK % CHUNK, i / CHUNK / CHUNK);
                        let y = k.y * CHUNK + l.y;
                        match ch.get(l) {
                            AIR => {
                                open += 1;
                                assert!(y >= 10 && y < ground - 6, "an opening at {y}, ground {ground}");
                            }
                            GRAVEL | MOSS => floor += 1,
                            _ => {}
                        }
                    }
                }
            }
        }
        println!("{open} open cells, {floor} floor");
        assert!(open > 2000, "tunnels: {open} cells");
        assert!(floor > open / 40, "floors: {floor}");
        let none = (0..900).map(|i| IVec3::new((i % 30) * 64, 0, (i / 30) * 64)).find(|p| (0..4).all(|k| c.region(p.x + k * 10, p.z + k * 10) == 0.0)).unwrap();
        for cy in 0..8 {
            let mut ch = Chunk::uniform(STONE);
            c.carve(IVec3::new(none.x / CHUNK, cy, none.z / CHUNK), |_, _| ground, &mut ch);
            assert!(ch.is_collapsed(), "rock carved where there are no caves");
        }
        for cy in 0..8 {
            for cx in 0..8 {
                let mut ch = Chunk::uniform(STONE);
                c.carve(IVec3::new(at.x + cx, cy, at.z), |_, _| p.wl() + 29, &mut ch);
                assert!(ch.is_collapsed(), "a cave under ground by the water");
            }
        }
        assert!(Caves::new(&GenParams::at_res(1)).is_none());
    }

    /// Carving a chunk gives the same cells as asking the fields about each
    /// cell alone: passing over the rock never misses a tunnel.
    #[test]
    fn passing_over_the_rock_misses_no_tunnel() {
        for res in [1, 4] {
            let (p, c) = caves(res);
            let ground = p.wl() + 60 * res;
            // a tunnel, found from the fields, and the chunks round it
            let land = cave_land(&c, res) * CHUNK;
            let mut probe = (0..40 * 40 * 8).map(|i| land + IVec3::new(i % 40 * 5 * res, p.wl() - 15 * res + i / 1600 * 3 * res, i / 40 % 40 * 5 * res));
            let hit = probe.find(|&q| c.open_at(q, ground)).expect("a tunnel near");
            let (mut open, mut cells) = (0, 0);
            for k in 0..27 {
                let k = hit.div_euclid(IVec3::splat(CHUNK)) + IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
                let mut ch = Chunk::uniform(STONE);
                c.carve(k, |_, _| ground, &mut ch);
                for i in (0..CHUNK * CHUNK * CHUNK).step_by(if res == 1 { 1 } else { 3 }) {
                    let l = IVec3::new(i % CHUNK, i / CHUNK % CHUNK, i / CHUNK / CHUNK);
                    let want = c.open_at(k * CHUNK + l, ground);
                    let floor = matches!(ch.get(l), GRAVEL | MOSS);
                    assert!(floor || (ch.get(l) == AIR) == want, "res {res}: cell {}", k * CHUNK + l);
                    open += want as usize;
                    cells += 1;
                }
            }
            println!("res {res}: {open} open of {cells} cells looked at");
            assert!(open > 100, "res {res}: {open} open cells");
        }
    }
}
