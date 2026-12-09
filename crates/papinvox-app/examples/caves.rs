//! A game's own terrain generator: rolling hills over caves that wind
//! through the rock, with glowing ore in their walls. The engine makes the
//! chunks in parallel from the seed, and a save (F5) stores only what was
//! dug or built since.
//!
//! ```text
//! cargo run --release -p papinvox-app --example caves
//! ```
//!
//! Dig down (left button), or blast your way in with the middle button.
//! Making the 64 × 32 × 64 m world at 5 cm cells takes about five seconds.

use papinvox_app::prelude::*;
use papinvox_core::gen::{chunk_from_fn, register_generator, BrickFill, Generator};
use papinvox_core::rng::{fbm, value_noise3};
use papinvox_core::world::Chunk;

/// All sizes in 10 cm units, so the landscape is the same at every voxel size.
struct Caves;

impl Caves {
    /// Ground height at a column, in cells.
    fn ground(p: &GenParams, x: i32, z: i32) -> i32 {
        let r = p.res as f32;
        let (fx, fz) = (x as f32 / r, z as f32 / r);
        ((90.0 + 60.0 * fbm(p.seed, fx / 220.0, fz / 220.0, 4)) * r) as i32
    }

    /// The two noise fields whose zero sets cross along the caves.
    fn cave_fields(p: &GenParams, c: IVec3) -> (f32, f32) {
        let f = c.as_vec3() / p.res as f32 / 90.0;
        let a = value_noise3(p.seed ^ 0xCA7E, f.x, f.y * 1.6, f.z) - 0.5;
        let b = value_noise3(p.seed ^ 0x7E11, f.x, f.y * 1.6, f.z) - 0.5;
        (a, b)
    }

    /// Open cave at a cell: where both fields are near zero, long winding
    /// tunnels about 2 m across, from 2 m under the ground down.
    fn cave(p: &GenParams, c: IVec3, ground: i32) -> bool {
        let r = p.res;
        if c.y > ground - 20 * r || c.y < 8 * r {
            return false;
        }
        let (a, b) = Self::cave_fields(p, c);
        a * a + b * b < 0.004
    }

    /// Can a brick (minimum corner `o`) hold cave? A field changes by at
    /// most 1.5 per noise unit along each axis, so far enough from zero at
    /// the brick's centre it stays away from zero in the whole brick.
    fn cave_possible(p: &GenParams, o: IVec3) -> bool {
        let (a, b) = Self::cave_fields(p, o + IVec3::splat(4));
        let half = 4.0 / p.res as f32 / 90.0; // half a brick, in noise units
        let slack = 1.5 * half * (1.0 + 1.6 + 1.0) * std::f32::consts::SQRT_2;
        (a * a + b * b).sqrt() < 0.004f32.sqrt() + slack
    }

    /// Glowing ore: one 20 cm block in 400.
    fn ore(p: &GenParams, c: IVec3) -> bool {
        let k = c.div_euclid(IVec3::splat(2 * p.res));
        papinvox_core::rng::hash2(p.seed ^ 0x0E, k.x + 7 * k.y, k.z).is_multiple_of(400)
    }

    fn material(p: &GenParams, c: IVec3, ground: i32, caves: bool) -> MaterialId {
        if c.y >= ground || (caves && Self::cave(p, c, ground)) {
            return AIR;
        }
        let depth = ground - 1 - c.y;
        if depth == 0 {
            ids::GRASS
        } else if depth < 6 * p.res {
            ids::DIRT
        } else if Self::ore(p, c) {
            ids::GLOW
        } else {
            ids::STONE
        }
    }
}

/// What a brick works out once: the ground of its 8 × 8 columns and whether
/// it can hold cave at all.
struct BrickInfo {
    ground: [[i32; 8]; 8],
    caves: bool,
}

impl Generator for Caves {
    fn key(&self) -> &str {
        "caves_example"
    }

    fn version(&self) -> u32 {
        1
    }

    fn chunk(&self, p: &GenParams, c: IVec3) -> Chunk {
        chunk_from_fn(
            c,
            |o| {
                // air well above the ground, from five columns: the hills
                // rise less than a metre over a brick
                let top = [(0, 0), (7, 0), (0, 7), (7, 7), (3, 3)].iter().map(|&(x, z)| Self::ground(p, o.x + x, o.z + z)).max().unwrap_or(0);
                if o.y >= top + 10 * p.res {
                    return BrickFill::Uniform(AIR);
                }
                let ground: [[i32; 8]; 8] = std::array::from_fn(|z| std::array::from_fn(|x| Self::ground(p, o.x + x as i32, o.z + z as i32)));
                let (lo, hi) = ground.iter().flatten().fold((i32::MAX, i32::MIN), |(l, h), &g| (l.min(g), h.max(g)));
                if o.y >= hi {
                    return BrickFill::Uniform(AIR);
                }
                let caves = o.y + 8 > 8 * p.res && o.y < hi - 20 * p.res && Self::cave_possible(p, o);
                // deep rock without cave or ore is one stone brick
                let deep = o.y + 8 <= lo - 6 * p.res;
                let s = 2 * p.res;
                let ore = (o.div_euclid(IVec3::splat(s)).z..=(o + IVec3::splat(7)).div_euclid(IVec3::splat(s)).z).any(|kz| {
                    (o.y.div_euclid(s)..=(o.y + 7).div_euclid(s))
                        .any(|ky| (o.x.div_euclid(s)..=(o.x + 7).div_euclid(s)).any(|kx| Self::ore(p, IVec3::new(kx, ky, kz) * s)))
                });
                if deep && !caves && !ore {
                    return BrickFill::Uniform(ids::STONE);
                }
                BrickFill::Cells(BrickInfo { ground, caves })
            },
            |b, q| {
                let l = q - c * papinvox_core::world::CHUNK;
                Self::material(p, q, b.ground[l.z.rem_euclid(8) as usize][l.x.rem_euclid(8) as usize], b.caves)
            },
        )
    }
}

struct Explore;

impl Game for Explore {
    fn start(&mut self, engine: &mut Engine) {
        engine.status = "Caves wind under the hills: dig or blast (middle button) your way in".into();
    }
}

fn main() -> Result<(), String> {
    // register before the world is built and before a save is loaded
    let scene = register_generator(Caves)?;
    let config = Config { title: "Caves".into(), res: 2, ..Config::default() };
    run(config, || GenParams::custom(scene, 7, IVec3::new(20, 10, 20) * papinvox_core::res(), papinvox_core::res()), Explore)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cargo test --release -p papinvox-app --example caves -- --nocapture`:
    /// the caves are there, under the ground, and how long the world takes.
    #[test]
    fn caves_open_under_the_hills() {
        for res in [1, 2] {
            papinvox_core::set_res(res);
            let scene = register_generator(Caves).unwrap();
            let p = GenParams::custom(scene, 7, IVec3::new(20, 10, 20) * res, res);
            let t = std::time::Instant::now();
            let w = papinvox_core::gen::generate_world(&p);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            // count open cells under the ground on a coarse grid
            let (mut under, mut open) = (0u32, 0u32);
            for x in (0..640 * res).step_by(4 * res as usize) {
                for z in (0..640 * res).step_by(4 * res as usize) {
                    let g = Caves::ground(&p, x, z);
                    for y in (0..g).step_by(2 * res as usize) {
                        under += 1;
                        open += (w.material(IVec3::new(x, y, z)) == AIR) as u32;
                    }
                }
            }
            let share = open as f32 / under as f32;
            println!("res {res}: {ms:.0} ms, {:.1} % of the ground is cave", share * 100.0);
            assert!(share > 0.005 && share < 0.15, "cave share {share}");
        }
    }
}
