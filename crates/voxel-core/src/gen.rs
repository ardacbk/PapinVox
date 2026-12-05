//! P05 (initial) — seeded, versioned terrain generator.
//!
//! Generation depends only on (seed, generator version, global coordinates),
//! so chunk load order never changes the result.

use crate::material::ids::*;
use crate::rng::{fbm, hash2};
use crate::world::{Brick, Chunk, MaterialId, World, BRICK, CELLS_PER_BRICK, CHUNK};
use glam::IVec3;

pub const GENERATOR_VERSION: u32 = 2; // v2: bridge deck stops at the bank (no tunnel)

#[derive(Clone, Debug)]
pub struct GenParams {
    pub seed: u32,
    /// World size in chunks (X, Y, Z). Default 20×10×20 = 64×32×64 m at 10 cm cells.
    pub chunks: IVec3,
    pub water_level: i32,
    pub trees: bool,
    pub bridge: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        Self { seed: 1337, chunks: IVec3::new(20, 10, 20), water_level: 96, trees: true, bridge: true }
    }
}

/// Centre line of the stream (z in cells) as a function of x.
pub fn stream_center_z(p: &GenParams, x: f32) -> f32 {
    let size_z = (p.chunks.z * CHUNK) as f32;
    size_z * 0.5 + 55.0 * (x / 110.0).sin() + 20.0 * (x / 47.0 + 1.3).sin()
}

/// Terrain height (number of solid cells in the column) and top material.
pub fn column(p: &GenParams, x: i32, z: i32) -> (i32, MaterialId) {
    let fx = x as f32;
    let fz = z as f32;
    let hills = fbm(p.seed, fx / 160.0, fz / 160.0, 5);
    let detail = fbm(p.seed ^ 0xABCD, fx / 23.0, fz / 23.0, 2);
    let mut h = 105.0 + hills * 90.0 + detail * 6.0;
    // Stream valley: smooth trench around the centre line.
    let d = (fz - stream_center_z(p, fx)).abs();
    let bed = (p.water_level - 18) as f32;
    let width = 26.0;
    let bank = 70.0;
    if d < bank {
        let t = ((d - width) / (bank - width)).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        let valley = bed + (d / width).min(1.0) * 6.0;
        h = valley + (h - valley) * s;
    }
    let hi = h.round() as i32;
    let top = if hi <= p.water_level + 2 { SAND } else { GRASS };
    (hi.max(1), top)
}

fn cell_material(p: &GenParams, y: i32, h: i32, top: MaterialId, x: i32, z: i32) -> MaterialId {
    if y < h {
        let dirt_depth = 4 + (hash2(p.seed, x, z) % 3) as i32;
        if y == h - 1 {
            top
        } else if y >= h - dirt_depth {
            if top == SAND {
                SAND
            } else {
                DIRT
            }
        } else if hash2(p.seed ^ 0x51, x / 3 + y * 7, z / 3).is_multiple_of(97) {
            GRAVEL
        } else {
            STONE
        }
    } else if y < p.water_level && h <= p.water_level {
        WATER
    } else {
        AIR
    }
}

/// Generate one chunk purely from global coordinates.
pub fn generate_chunk(p: &GenParams, c: IVec3) -> Chunk {
    let mut chunk = Chunk::default();
    let base = c * CHUNK;
    let mut heights = [[(0i32, AIR); CHUNK as usize]; CHUNK as usize];
    for lz in 0..CHUNK {
        for lx in 0..CHUNK {
            heights[lz as usize][lx as usize] = column(p, base.x + lx, base.z + lz);
        }
    }
    for bz in 0..4 {
        for by in 0..4 {
            for bx in 0..4 {
                let y0 = base.y + by * BRICK;
                let (mut hmin, mut hmax) = (i32::MAX, i32::MIN);
                for lz in 0..BRICK {
                    for lx in 0..BRICK {
                        let (h, _) = heights[(bz * BRICK + lz) as usize][(bx * BRICK + lx) as usize];
                        hmin = hmin.min(h);
                        hmax = hmax.max(h);
                    }
                }
                let slot = (bx + by * 4 + bz * 16) as usize;
                if y0 + BRICK <= hmin - 8 && hash_free_stone(p, base, bx, by, bz) {
                    chunk.bricks[slot] = Brick::Uniform(STONE);
                    continue;
                }
                if y0 >= hmax.max(p.water_level) {
                    continue; // empty
                }
                let mut d = Box::new([AIR; CELLS_PER_BRICK]);
                for lz in 0..BRICK {
                    for ly in 0..BRICK {
                        for lx in 0..BRICK {
                            let gx = base.x + bx * BRICK + lx;
                            let gz = base.z + bz * BRICK + lz;
                            let (h, top) = heights[(bz * BRICK + lz) as usize][(bx * BRICK + lx) as usize];
                            d[(lx + ly * BRICK + lz * BRICK * BRICK) as usize] = cell_material(p, y0 + ly, h, top, gx, gz);
                        }
                    }
                }
                let mut b = Brick::Mixed(d);
                b.compact();
                chunk.bricks[slot] = b;
            }
        }
    }
    chunk
}

/// Deep bricks are uniform stone unless a gravel vein crosses them.
fn hash_free_stone(p: &GenParams, base: IVec3, bx: i32, by: i32, bz: i32) -> bool {
    // Cheap conservative check: gravel only appears where the hash hits; sample the brick.
    for lz in 0..BRICK {
        for ly in 0..BRICK {
            for lx in 0..BRICK {
                let x = base.x + bx * BRICK + lx;
                let y = base.y + by * BRICK + ly;
                let z = base.z + bz * BRICK + lz;
                if hash2(p.seed ^ 0x51, x / 3 + y * 7, z / 3).is_multiple_of(97) {
                    return false;
                }
            }
        }
    }
    true
}

/// Generate the whole bounded world, then decorate (trees, bridge).
pub fn generate_world(p: &GenParams) -> World {
    let mut w = World::new();
    for cz in 0..p.chunks.z {
        for cy in 0..p.chunks.y {
            for cx in 0..p.chunks.x {
                let c = IVec3::new(cx, cy, cz);
                w.insert_chunk(c, generate_chunk(p, c));
            }
        }
    }
    if p.trees {
        place_trees(p, &mut w);
    }
    if p.bridge {
        place_bridge(p, &mut w);
    }
    w.compact_all();
    w.mark_all_dirty();
    w
}

fn in_bounds(p: &GenParams, q: IVec3) -> bool {
    let max = p.chunks * CHUNK;
    q.x >= 0 && q.y >= 0 && q.z >= 0 && q.x < max.x && q.y < max.y && q.z < max.z
}

fn place_trees(p: &GenParams, w: &mut World) {
    let size = p.chunks * CHUNK;
    let grid = 44;
    for gz in 0..size.z / grid {
        for gx in 0..size.x / grid {
            let h = hash2(p.seed ^ 0x7EE, gx, gz);
            if h.is_multiple_of(3) {
                continue;
            }
            let x = gx * grid + 6 + (h % (grid as u32 - 12)) as i32;
            let z = gz * grid + 6 + ((h >> 8) % (grid as u32 - 12)) as i32;
            let (ground, top) = column(p, x, z);
            if top != GRASS || ground <= p.water_level + 6 {
                continue;
            }
            let trunk_h = 34 + ((h >> 16) % 22) as i32;
            let r_leaf = 10.0 + ((h >> 4) % 6) as f32;
            for y in ground..ground + trunk_h {
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        let q = IVec3::new(x + dx, y, z + dz);
                        if in_bounds(p, q) {
                            w.set_raw(q, LOG);
                        }
                    }
                }
            }
            let centre = IVec3::new(x, ground + trunk_h, z);
            let r = r_leaf.ceil() as i32;
            for dz in -r..=r {
                for dy in -r..=r {
                    for dx in -r..=r {
                        let d = IVec3::new(dx, dy, dz);
                        let jitter = (hash2(p.seed ^ 0x1EAF, centre.x + dx * 31 + dy, centre.z + dz * 17) % 100) as f32 / 100.0;
                        let dist2 = (dx * dx) as f32 + (dy * dy) as f32 * 1.6 + (dz * dz) as f32;
                        if dist2 <= (r_leaf - jitter * 2.5).powi(2) {
                            let q = centre + d;
                            if in_bounds(p, q) && w.material(q) == AIR {
                                w.set_raw(q, LEAVES);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A wooden footbridge across the stream with posts down to the bed —
/// the structure the P07 "cut the last support" scenario will act on.
fn place_bridge(p: &GenParams, w: &mut World) {
    let x0 = (p.chunks.x * CHUNK) / 2 - 6;
    let x1 = x0 + 12;
    let zc = stream_center_z(p, (x0 + x1) as f32 * 0.5).round() as i32;
    let deck_y = p.water_level + 14;
    let half_span = 62;
    for z in zc - half_span..=zc + half_span {
        for x in x0..x1 {
            let q = IVec3::new(x, deck_y, z);
            // stop where the bank rises above the deck instead of tunnelling into it
            if column(p, x, z).0 > deck_y + 1 {
                continue;
            }
            if in_bounds(p, q) {
                w.set_raw(q, PLANKS);
                // clear headroom above the deck so it is walkable
                for y in 1..20 {
                    let a = q + IVec3::new(0, y, 0);
                    if in_bounds(p, a) && w.material(a) != LEAVES {
                        w.set_raw(a, AIR);
                    }
                }
            }
        }
        if column(p, x0, z).0 > deck_y + 1 || column(p, x1 - 1, z).0 > deck_y + 1 {
            continue;
        }
        // railings
        if (z - zc).rem_euclid(8) == 0 {
            for x in [x0, x1 - 1] {
                for y in 1..8 {
                    w.set_raw(IVec3::new(x, deck_y + y, z), LOG);
                }
            }
        }
        for x in [x0, x1 - 1] {
            w.set_raw(IVec3::new(x, deck_y + 8, z), LOG);
        }
    }
    // support posts at both ends and two in the stream
    for &pz in &[zc - half_span + 4, zc - 20, zc + 20, zc + half_span - 4] {
        for &px in &[x0 + 1, x1 - 3] {
            let mut y = deck_y - 1;
            while y > 0 {
                let mut hit = false;
                for dz in 0..2 {
                    for dx in 0..2 {
                        let q = IVec3::new(px + dx, y, pz + dz);
                        let m = w.material(q);
                        if m != AIR && m != WATER {
                            hit = true;
                        } else {
                            w.set_raw(q, LOG);
                        }
                    }
                }
                if hit {
                    break;
                }
                y -= 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// P05-T01: generation order must not change content or shared faces.
    #[test]
    fn load_order_independent() {
        let p = GenParams { chunks: IVec3::new(4, 6, 4), ..Default::default() };
        let mut coords = vec![];
        for z in 0..4 {
            for y in 0..6 {
                for x in 0..4 {
                    coords.push(IVec3::new(x, y, z));
                }
            }
        }
        let fwd: Vec<_> = coords.iter().map(|&c| (c, generate_chunk(&p, c).bricks)).collect();
        let mut rev = coords.clone();
        rev.reverse();
        for c in rev {
            let b = generate_chunk(&p, c).bricks;
            let f = &fwd.iter().find(|(k, _)| *k == c).unwrap().1;
            assert_eq!(&b, f, "chunk {c} differs");
        }
    }

    #[test]
    fn world_has_terrain_and_water() {
        let p = GenParams { chunks: IVec3::new(6, 6, 20), trees: false, bridge: false, ..Default::default() };
        let w = generate_world(&p);
        let counts = w.material_counts();
        assert!(counts.get(&STONE).copied().unwrap_or(0) > 0);
        assert!(counts.get(&WATER).copied().unwrap_or(0) > 0, "stream must contain water");
    }
}
