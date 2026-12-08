//! The distant land around the landscape: what the coarse levels of
//! [`crate::lod`] show outside the bounded world.
//!
//! Its ground is the landscape's own ground ([`crate::gen`]'s relief, stream
//! included) plus a *lift* that is zero at the world's edge and grows with
//! the distance from it: rolling country first, then, where a slow mask
//! allows, ridged mountains with snow on their tops. The stream runs on out
//! of the world in a valley the lift leaves alone, and low ground fills with
//! water up to the landscape's water level. Trees stand in loose forests,
//! pines higher up, drawn in the cells of each level (a crown keeps about
//! its volume when the cells are coarser than its leaves).
//!
//! It is only drawn: nobody walks there, and it is made again from the seed
//! whenever the world is.

use crate::gen::{relief, small_world, stream_at_f, GenParams, Scene, StreamAt};
use crate::lod::FarTerrain;
use crate::material::ids::{
    BARK_BIRCH, BARK_PINE, BARK_PLANE, DIRT, GRASS, GRAVEL, LEAVES, LEAVES_AUTUMN, LEAVES_BIRCH, LEAVES_COPPER, LEAVES_PINE, LOG, SAND, SNOW, STONE, WATER,
};
use crate::rng::{hash2, value_noise};
use crate::world::{Brick, Chunk, MaterialId, AIR, BRICK, CELLS_PER_BRICK, CHUNK};
use glam::{IVec2, Vec2};
use std::ops::Range;

// Lengths below are in 10 cm units, like the landscape's.

/// The lift starts this far past the world's edge and is whole this far.
const RAMP: (f32, f32) = (30.0, 2000.0);
/// The highest the relief alone reaches (hills, detail).
const RELIEF_MAX: f32 = 201.0;
/// The most the lift adds (see [`FarLand::lift`]).
const LIFT_MAX: f32 = 3000.0;
/// The tallest far tree.
const TREE_MAX: f32 = 170.0;
/// Snow lies above this height (± its noise).
const SNOW_LINE: f32 = 1500.0;
/// Trees stop and loose rock starts around this height.
const TREE_LINE: f32 = 1150.0;
/// One tree at most per square of this side.
const TREE_GRID: f32 = 60.0;
/// The widest crown reaches this far from its trunk.
const CROWN_MAX: f32 = 50.0;
/// Cells wider than this show woods as a canopy instead of trees.
const CANOPY_CELL: f32 = 8.5;

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Fractal value noise in 0..1 whose octaves are turned against each other,
/// so that the lattice does not show as ridges along the axes.
fn fbm_turned(seed: u32, x: f32, z: f32, octaves: u32) -> f32 {
    let (mut x, mut z) = (x, z);
    let (mut sum, mut amp, mut norm) = (0.0, 0.5, 0.0);
    for o in 0..octaves {
        sum += amp * value_noise(seed.wrapping_add(o * 1013), x, z);
        norm += amp;
        amp *= 0.5;
        // twice the frequency, turned by about 37°
        (x, z) = (1.6 * x - 1.2 * z + 17.3, 1.2 * x + 1.6 * z - 9.1);
    }
    sum / norm
}

/// Ridged noise in 0..1: sharp crests where the noise crosses its middle,
/// each octave weighted by the one before, so that the fine crests sit on
/// the big ones and the valleys between stay smooth.
fn ridged(seed: u32, x: f32, z: f32, octaves: u32) -> f32 {
    let (mut x, mut z) = (x, z);
    let (mut sum, mut amp, mut norm, mut weight) = (0.0, 0.5, 0.0, 1.0);
    for o in 0..octaves {
        let v = value_noise(seed.wrapping_add(o * 977), x, z);
        let r = 1.0 - (2.0 * v - 1.0).abs();
        let r = r * r;
        sum += amp * r * weight;
        norm += amp;
        weight = (r * 1.5).min(1.0);
        amp *= 0.5;
        (x, z) = (1.6 * x - 1.2 * z + 31.7, 1.2 * x + 1.6 * z + 4.3);
    }
    sum / norm
}

/// One far tree, in 10 cm units.
#[derive(Clone, Copy, Debug)]
struct Tree {
    x: f32,
    z: f32,
    /// Ground under the trunk.
    y: f32,
    height: f32,
    pine: bool,
    wood: MaterialId,
    leaf: MaterialId,
    seed: u32,
}

/// A tree's kind from its hash and the height it grows at: (pine, wood,
/// leaves). Pines take over higher up.
fn kind(h: u32, y: f32) -> (bool, MaterialId, MaterialId) {
    if unit(hash2(h, 3, 0)) < 0.15 + 0.8 * smoothstep(250.0, 700.0, y) {
        return (true, BARK_PINE, LEAVES_PINE);
    }
    let (wood, leaf) = match (unit(hash2(h, 4, 0)) * 20.0) as u32 {
        0..=9 => (LOG, LEAVES),
        10..=13 => (BARK_BIRCH, LEAVES_BIRCH),
        14..=16 => (LOG, LEAVES_AUTUMN),
        _ => (BARK_PLANE, LEAVES_COPPER),
    };
    (false, wood, leaf)
}

/// The ground of one column of level cells.
#[derive(Clone, Copy)]
struct Col {
    /// Solid cells.
    h: i32,
    top: MaterialId,
    sub: MaterialId,
    /// Cells from here up to the top are `sub`, stone below.
    sub_lo: i32,
    /// Forest canopy (coarse levels) from `leaf_lo` up to `leaf_hi`.
    leaf: MaterialId,
    leaf_lo: i32,
    leaf_hi: i32,
}

impl Col {
    #[inline]
    fn material(&self, y: i32, water: i32) -> MaterialId {
        if y >= self.h {
            if y >= self.leaf_lo && y < self.leaf_hi {
                self.leaf
            } else if y < water {
                WATER
            } else {
                AIR
            }
        } else if y == self.h - 1 {
            self.top
        } else if y >= self.sub_lo {
            self.sub
        } else {
            STONE
        }
    }
}

/// The distant land of one landscape (see the module).
pub struct FarLand {
    p: GenParams,
    /// The world's size in 10 cm units (x, z).
    size: Vec2,
}

impl FarLand {
    /// The land around the landscape `p`; None for the other scenes and
    /// for test-sized landscapes.
    pub fn new(p: &GenParams) -> Option<Self> {
        let size = p.size();
        (p.scene == Scene::Landscape && !small_world(p)).then(|| Self { p: p.clone(), size: Vec2::new(size.x as f32, size.z as f32) / p.res as f32 })
    }

    /// How far (x, z) is outside the world.
    fn outside(&self, x: f32, z: f32) -> f32 {
        let dx = (-x).max(x - self.size.x).max(0.0);
        let dz = (-z).max(z - self.size.y).max(0.0);
        (dx * dx + dz * dz).sqrt()
    }

    /// What the distant land adds to the relief at (x, z), before the
    /// ramp: broad lowlands and uplands, rolling hills, and mountains.
    fn lift(&self, x: f32, z: f32) -> f32 {
        let s = self.p.seed;
        let land = fbm_turned(s ^ 0xC0A7, x / 24000.0, z / 24000.0, 3);
        let hills = fbm_turned(s ^ 0xC1A7, x / 1200.0, z / 1200.0, 4);
        let range = smoothstep(0.42, 0.6, fbm_turned(s ^ 0xC3A7, x / 30000.0, z / 30000.0, 2));
        let peaks = if range > 0.0 { ridged(s ^ 0xC2A7, x / 7000.0, z / 7000.0, 5) } else { 0.0 };
        (land - 0.45) * 500.0 + (hills - 0.5) * 250.0 + peaks * range * 2600.0
    }

    /// Ground height at (x, z); `st` is the stream at x.
    fn height(&self, x: f32, z: f32, st: &StreamAt) -> f32 {
        let base = relief(&self.p, x, z, st);
        let ramp = smoothstep(RAMP.0, RAMP.1, self.outside(x, z));
        if ramp == 0.0 {
            return base;
        }
        // the stream keeps its valley: the lift fades in over 60 m from its banks
        let across = (z - st.zc).abs() * st.across;
        let bank = st.bank_lo.max(st.bank_hi);
        let open = smoothstep(bank, bank + 600.0, across);
        base + self.lift(x, z) * ramp * open
    }

    fn stream(&self, x: f32) -> StreamAt {
        stream_at_f(&self.p, x * self.p.res as f32)
    }

    /// The tree of square (gx, gz), if one grows there.
    fn tree(&self, gx: i32, gz: i32) -> Option<Tree> {
        let s = self.p.seed;
        let h = hash2(s ^ 0x7EE5, gx, gz);
        let x = (gx as f32 + 0.15 + 0.7 * unit(h)) * TREE_GRID;
        let z = (gz as f32 + 0.15 + 0.7 * unit(hash2(h, 1, 0))) * TREE_GRID;
        if self.outside(x, z) < 80.0 {
            return None; // a clearing around the world, whose own trees end at its edge
        }
        if unit(hash2(h, 2, 0)) >= self.woods(x, z) {
            return None;
        }
        let st = self.stream(x);
        let y = self.height(x, z, &st);
        if !self.tree_ground(x, z, y) {
            return None;
        }
        let slope = (self.height(x + 15.0, z, &st) - y).abs().max((self.height(x, z + 15.0, &st) - y).abs()) / 15.0;
        if slope > 0.75 {
            return None;
        }
        let (pine, wood, leaf) = kind(h, y);
        let height = (90.0 + 70.0 * unit(hash2(h, 5, 0))) * if pine { 1.05 } else { 1.0 };
        Some(Tree { x, z, y, height: height.min(TREE_MAX), pine, wood, leaf, seed: h })
    }

    /// The share of squares with a tree at (x, z): loose woods and open
    /// country between them.
    fn woods(&self, x: f32, z: f32) -> f32 {
        smoothstep(0.42, 0.62, fbm_turned(self.p.seed ^ 0xF0E5, x / 3000.0, z / 3000.0, 3)) * 0.85 + 0.03
    }

    /// Can a tree grow on ground `y` high at (x, z)? Not in or by the water,
    /// not above the tree line.
    fn tree_ground(&self, x: f32, z: f32, y: f32) -> bool {
        let line = TREE_LINE + (value_noise(self.p.seed ^ 0x7E1, x / 500.0, z / 500.0) - 0.5) * 300.0;
        y >= self.p.water_level as f32 + 4.0 && y <= line
    }

    /// Trees reaching the box from `lo` to `hi` (x, z).
    fn trees_over(&self, lo: Vec2, hi: Vec2) -> Vec<Tree> {
        let g0 = ((lo - CROWN_MAX) / TREE_GRID).floor().as_ivec2();
        let g1 = ((hi + CROWN_MAX) / TREE_GRID).floor().as_ivec2();
        let mut out = vec![];
        for gz in g0.y..=g1.y {
            for gx in g0.x..=g1.x {
                out.extend(self.tree(gx, gz));
            }
        }
        out
    }

    /// The ground of the column of level cells at (`x`, `z`) (centre, 10 cm
    /// units) with the heights around it, in cells `cell` units wide. Where
    /// cells are too coarse for trees (`canopy`), woods are a layer of
    /// leaves over the ground in some of the columns.
    fn col(&self, x: f32, z: f32, h: f32, around: [f32; 4], cell: f32, canopy: bool) -> Col {
        let s = self.p.seed;
        let wl = self.p.water_level as f32;
        let slope = (around[0] - around[1]).abs().max((around[2] - around[3]).abs()) / (2.0 * cell);
        let cells = ((h / cell).round() as i32).max(1);
        let snow = SNOW_LINE + (value_noise(s ^ 0x5A0, x / 600.0, z / 600.0) - 0.5) * 400.0;
        let rocks = value_noise(s ^ 0x570, x / 90.0, z / 90.0);
        let (top, sub) = if h <= wl + 3.0 {
            (SAND, SAND)
        } else if slope > 1.0 {
            (STONE, STONE)
        } else if h > snow {
            (SNOW, STONE)
        } else if h > TREE_LINE && slope > 0.5 {
            (GRAVEL, STONE)
        } else if slope > 0.45 && rocks > 0.72 {
            (STONE, STONE)
        } else {
            (GRASS, DIRT)
        };
        let sub_lo = cells - 1 - ((6.0 / cell).ceil() as i32).max(1);
        let mut col = Col { h: cells, top, sub, sub_lo, leaf: AIR, leaf_lo: 0, leaf_hi: 0 };
        if canopy && slope <= 0.75 && self.outside(x, z) >= 80.0 && self.tree_ground(x, z, h) {
            // crowns cover about half the ground of a wood
            let k = hash2(s ^ 0xCA90, (x * 4.0).floor() as i32, (z * 4.0).floor() as i32);
            if unit(k) < self.woods(x, z) * 0.55 {
                let (_, _, leaf) = kind(k, h);
                col.leaf = leaf;
                col.leaf_lo = cells + (44.0 / cell).floor() as i32;
                col.leaf_hi = (cells + ((118.0 + 40.0 * unit(hash2(k, 7, 0))) / cell).round() as i32).max(col.leaf_lo + 1);
            }
        }
        col
    }
}

/// Write `m` into the air cells from x0 up to x1 (exclusive) of row (y, z)
/// of a column of chunks (`chunks[k]` is chunk y `cy0 + k`), in level cells
/// relative to the column's corner.
fn put_row(chunks: &mut [Option<Chunk>], cy0: i32, x0: i32, x1: i32, y: i32, z: i32, m: MaterialId) {
    let (x0, x1) = (x0.max(0), x1.min(CHUNK));
    if x0 >= x1 || !(0..CHUNK).contains(&z) {
        return;
    }
    let k = y.div_euclid(CHUNK) - cy0;
    let Some(slot) = (k >= 0).then_some(k as usize).and_then(|k| chunks.get_mut(k)) else { return };
    let ch = slot.get_or_insert_with(Chunk::default);
    let ly = y.rem_euclid(CHUNK);
    let mut x = x0;
    while x < x1 {
        let bx = x / BRICK;
        let end = x1.min((bx + 1) * BRICK);
        let brick = ch.brick_mut((bx + (ly / BRICK) * 4 + (z / BRICK) * 16) as usize);
        for lx in x..end {
            let i = ((lx % BRICK) + (ly % BRICK) * BRICK + (z % BRICK) * BRICK * BRICK) as usize;
            if brick.get(i) == AIR {
                brick.set(i, m);
            }
        }
        x = end;
    }
}

impl FarLand {
    /// Draw `t` into a column of level cells `cell` units wide whose corner
    /// cell is `o` (x, z, in cells).
    fn draw_tree(&self, t: &Tree, chunks: &mut [Option<Chunk>], cy0: i32, o: IVec2, cell: f32) {
        // cells are tested at their centres; crowns grow by under half a
        // cell, so that one a little smaller than a cell still shows
        let grow = 0.45 * cell;
        let ci = |u: f32| (u / cell).floor() as i32;
        // the range of cells whose centres are within `r` of `c`
        let span = |c: f32, r: f32| ((((c - r) / cell) - 0.5).ceil() as i32, (((c + r) / cell) - 0.5).floor() as i32 + 1);
        // the cells of a disc at height y, but for those within `hole`
        let disc = |chunks: &mut [Option<Chunk>], y: i32, cx: f32, cz: f32, r: f32, hole: f32, m: MaterialId| {
            let (z0, z1) = span(cz, r);
            for z in z0.max(o.y)..z1.min(o.y + CHUNK) {
                let dz = (z as f32 + 0.5) * cell - cz;
                let (x0, x1) = span(cx, (r * r - dz * dz).max(0.0).sqrt());
                let inner = hole * hole - dz * dz;
                let (i0, i1) = if hole > 0.0 && inner > 0.0 { span(cx, inner.sqrt()) } else { (x1, x1) };
                let (i0, i1) = if i0 < i1 { (i0.max(x0), i1.min(x1)) } else { (x1, x1) };
                put_row(chunks, cy0, x0 - o.x, i0 - o.x, y, z - o.y, m);
                put_row(chunks, cy0, i1 - o.x, x1 - o.x, y, z - o.y, m);
            }
        };
        // a round solid from its radius at each height of cells: only a
        // shell of it, thick enough that no ray slips through (what is
        // inside is never seen, and costs no cells)
        let shell = 1.5 * cell;
        let solid = |chunks: &mut [Option<Chunk>], ys: (i32, i32), cx: f32, cz: f32, rad: &dyn Fn(i32) -> f32, m: MaterialId| {
            let lo = cy0 * CHUNK;
            let hi = lo + chunks.len() as i32 * CHUNK;
            for y in ys.0.max(lo)..ys.1.min(hi) {
                let r = rad(y);
                if r <= 0.0 {
                    continue;
                }
                let hole = r.min(rad(y - 1)).min(rad(y + 1)) - shell;
                disc(chunks, y, cx, cz, r, hole, m);
            }
        };
        let (tx, tz) = (t.x, t.z);
        if tx + CROWN_MAX < o.x as f32 * cell
            || tz + CROWN_MAX < o.y as f32 * cell
            || tx - CROWN_MAX > (o.x + CHUNK) as f32 * cell
            || tz - CROWN_MAX > (o.y + CHUNK) as f32 * cell
        {
            return;
        }
        let trunk_top = t.y + t.height * if t.pine { 0.9 } else { 0.55 };
        let trunk_r = if t.pine { 2.2 } else { 3.0 };
        for y in ci(t.y - 5.0)..=ci(trunk_top) {
            put_row(chunks, cy0, ci(tx) - o.x, ci(tx) + 1 - o.x, y, ci(tz) - o.y, t.wood);
            disc(chunks, y, tx, tz, trunk_r, 0.0, t.wood);
        }
        if t.pine {
            // tiers of a cone, each wide at its foot
            let (y0, y1) = (t.y + 0.18 * t.height, t.y + t.height);
            let rb = 0.26 * t.height;
            let rad = |y: i32| {
                if y < ci(y0) || y > ci(y1) {
                    return 0.0;
                }
                let k = (((y as f32 + 0.5) * cell - y0) / (y1 - y0)).clamp(0.0, 1.0);
                let tier = 0.72 + 0.28 * (1.0 - (k * 4.0).fract());
                rb * (1.0 - k) * tier + grow
            };
            solid(chunks, (ci(y0), ci(y1) + 1), tx, tz, &rad, t.leaf);
        } else {
            // a main mass and four lobes around it
            let r0 = 0.3 * t.height;
            let c = glam::Vec3::new(tx, t.y + 0.64 * t.height, tz);
            let mut balls = vec![(c, 0.78 * r0)];
            for k in 0..4 {
                let a = (k as f32 + unit(hash2(t.seed, 10 + k, 0))) * std::f32::consts::FRAC_PI_2;
                let up = (unit(hash2(t.seed, 20 + k, 0)) - 0.4) * 0.6 * r0;
                balls.push((c + glam::Vec3::new(a.cos() * 0.5 * r0, up, a.sin() * 0.5 * r0), (0.55 + 0.15 * unit(hash2(t.seed, 30 + k, 0))) * r0));
            }
            for (b, r) in balls {
                let r = r + grow;
                let rad = |y: i32| {
                    let dy = (y as f32 + 0.5) * cell - b.y;
                    (r * r - dy * dy).max(0.0).sqrt()
                };
                let (y0, y1) = span(b.y, r);
                solid(chunks, (y0, y1), b.x, b.z, &rad, t.leaf);
            }
        }
    }
}

impl FarTerrain for FarLand {
    fn column(&self, shift: u32, cx: i32, cz: i32, cy: Range<i32>) -> Vec<Option<Chunk>> {
        let res = self.p.res as f32;
        let cell = (1 << shift) as f32 / res;
        let o = IVec2::new(cx, cz) * CHUNK;
        // heights at the cell centres, one cell more on every side (slopes).
        // The ground has no detail under a metre or so: it is sampled every
        // `step` cells on a lattice shared by all columns of the level, and
        // the cells between are interpolated.
        const N: usize = CHUNK as usize + 2;
        let step = ((12.0 / cell) as i32).clamp(2, 8);
        let step = 1 << (31 - step.leading_zeros()); // a power of two, so it divides a chunk
        let k = (CHUNK / step + 3) as usize; // samples per side: one lattice step before and two after
        let mut grid = vec![0.0f32; k * k];
        for a in 0..k {
            let x = ((o.x + (a as i32 - 1) * step) as f32 + 0.5) * cell;
            let st = self.stream(x);
            for b in 0..k {
                let z = ((o.y + (b as i32 - 1) * step) as f32 + 0.5) * cell;
                grid[a + b * k] = self.height(x, z, &st);
            }
        }
        let mut hs = vec![0.0f32; N * N];
        for i in 0..N {
            // cell i - 1 of the column; lattice point a is cell (a - 1) * step
            let fi = (i as i32 - 1 + step) as f32 / step as f32;
            let (a, u) = (fi.floor() as usize, fi.fract());
            for j in 0..N {
                let fj = (j as i32 - 1 + step) as f32 / step as f32;
                let (b, v) = (fj.floor() as usize, fj.fract());
                let g = |a: usize, b: usize| grid[a + b * k];
                let lo = g(a, b) + (g(a + 1, b) - g(a, b)) * u;
                let hi = g(a, b + 1) + (g(a + 1, b + 1) - g(a, b + 1)) * u;
                hs[i + j * N] = lo + (hi - lo) * v;
            }
        }
        let canopy = cell > CANOPY_CELL;
        let mut cols = vec![Col { h: 0, top: AIR, sub: AIR, sub_lo: 0, leaf: AIR, leaf_lo: 0, leaf_hi: 0 }; (CHUNK * CHUNK) as usize];
        for lz in 0..CHUNK as usize {
            for lx in 0..CHUNK as usize {
                let k = (lx + 1) + (lz + 1) * N;
                let (x, z) = (((o.x + lx as i32) as f32 + 0.5) * cell, ((o.y + lz as i32) as f32 + 0.5) * cell);
                cols[lx + lz * CHUNK as usize] = self.col(x, z, hs[k], [hs[k + 1], hs[k - 1], hs[k + N], hs[k - N]], cell, canopy);
            }
        }
        let water = (self.p.water_level as f32 / cell).round() as i32;
        let mut chunks: Vec<Option<Chunk>> = cy
            .clone()
            .map(|cy| {
                let y0 = cy * CHUNK;
                let mut ch = Chunk::default();
                let mut any = false;
                for bz in 0..4 {
                    for bx in 0..4 {
                        let (mut hmax, mut deep) = (i32::MIN, i32::MAX);
                        for lz in bz * BRICK..(bz + 1) * BRICK {
                            for lx in bx * BRICK..(bx + 1) * BRICK {
                                let c = &cols[(lx + lz * CHUNK) as usize];
                                hmax = hmax.max(c.h).max(c.leaf_hi);
                                deep = deep.min(c.sub_lo.min(c.h - 1));
                            }
                        }
                        for by in 0..4 {
                            let b0 = y0 + by * BRICK;
                            let slot = (bx + by * 4 + bz * 16) as usize;
                            let brick = if b0 + BRICK <= deep {
                                Brick::Uniform(STONE)
                            } else if b0 >= hmax.max(water) {
                                continue;
                            } else if b0 >= hmax && b0 + BRICK <= water {
                                Brick::Uniform(WATER)
                            } else {
                                let mut d = Box::new([AIR; CELLS_PER_BRICK]);
                                for lz in 0..BRICK {
                                    for lx in 0..BRICK {
                                        let c = &cols[(bx * BRICK + lx + (bz * BRICK + lz) * CHUNK) as usize];
                                        for ly in 0..BRICK {
                                            d[(lx + ly * BRICK + lz * BRICK * BRICK) as usize] = c.material(b0 + ly, water);
                                        }
                                    }
                                }
                                let mut b = Brick::Mixed(d);
                                b.compact();
                                b
                            };
                            if brick != Brick::Empty {
                                *ch.brick_mut(slot) = brick;
                                any = true;
                            }
                        }
                    }
                }
                any.then_some(ch)
            })
            .collect();
        if !canopy {
            let lo = o.as_vec2() * cell;
            for t in self.trees_over(lo, lo + Vec2::splat(CHUNK as f32 * cell)) {
                self.draw_tree(&t, &mut chunks, cy.start, o, cell);
            }
        }
        for ch in chunks.iter_mut().flatten() {
            ch.compact();
        }
        chunks
    }

    fn top(&self, lo: IVec2, hi: IVec2) -> i32 {
        let res = self.p.res as f32;
        let (lo, hi) = (lo.as_vec2() / res, hi.as_vec2() / res);
        let far = [lo, hi, Vec2::new(lo.x, hi.y), Vec2::new(hi.x, lo.y)].iter().map(|c| self.outside(c.x, c.y)).fold(0.0, f32::max);
        let top = RELIEF_MAX + smoothstep(RAMP.0, RAMP.1, far) * LIFT_MAX + TREE_MAX + 10.0;
        (top * res).ceil() as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::column;

    /// At the world's edge the far land is the world's own ground; further
    /// out it rises into hills and mountains, with snow on some tops, and
    /// trees grow in it.
    #[test]
    fn the_far_land_continues_the_world_and_rises() {
        let p = GenParams::default();
        let far = FarLand::new(&p).expect("the default landscape has far land");
        let size = p.size();
        // along the edges the heights agree (to a cell)
        for k in (0..size.x).step_by(37) {
            for (x, z) in [(k, 0), (k, size.z - 1), (0, k), (size.x - 1, k)] {
                let (h, _) = column(&p, x, z);
                let st = far.stream(x as f32 + 0.5);
                let f = far.height(x as f32 + 0.5, z as f32 + 0.5, &st);
                assert!((f - h as f32).abs() <= 2.0, "edge ({x}, {z}): far {f} world {h}");
            }
        }
        // a ring 2 km out: higher on average, mountains somewhere, some snow
        let (mut sum, mut highest, mut n) = (0.0, f32::MIN, 0);
        let c = Vec2::new(size.x as f32, size.z as f32) * 0.5;
        for a in 0..720 {
            let t = a as f32 / 720.0 * std::f32::consts::TAU;
            for r in [5000.0, 10000.0, 20000.0] {
                let (x, z) = (c.x + t.cos() * r, c.y + t.sin() * r);
                let h = far.height(x, z, &far.stream(x));
                sum += h;
                highest = highest.max(h);
                n += 1;
            }
        }
        let mean = sum / n as f32;
        println!("far land: mean {:.0} m, highest {:.0} m", mean / 10.0, highest / 10.0);
        assert!(mean > 150.0 && highest > SNOW_LINE, "mean {mean}, highest {highest}");
        let trees = far.trees_over(Vec2::splat(-6000.0), Vec2::splat(-3000.0));
        assert!(trees.len() > 100 && trees.iter().any(|t| t.pine) && trees.iter().any(|t| !t.pine), "{} trees", trees.len());
    }

    /// A far column has ground, its top material, water where it is low and
    /// trees, and its bound covers it.
    #[test]
    fn far_columns_are_filled_and_bounded() {
        let p = GenParams::default();
        let far = FarLand::new(&p).unwrap();
        let mut seen = std::collections::HashSet::new();
        for (shift, cx, cz) in [(3u32, -10, 5), (5, 20, -12), (2, -6, -6), (6, 30, 30)] {
            let top = far.top(IVec2::new(cx, cz) * (CHUNK << shift), IVec2::new(cx + 1, cz + 1) * (CHUNK << shift)) >> shift;
            let cy = 0..(top + CHUNK - 1) / CHUNK + 1;
            let chunks = far.column(shift, cx, cz, cy.clone());
            assert!(chunks[0].is_some(), "ground at the bottom");
            assert!(chunks.last().unwrap().is_none(), "nothing above the bound (shift {shift})");
            for ch in chunks.iter().flatten() {
                for b in ch.bricks() {
                    for i in 0..CELLS_PER_BRICK {
                        seen.insert(b.get(i));
                    }
                }
            }
        }
        assert!(seen.contains(&STONE) && seen.contains(&GRASS), "{seen:?}");
    }
}
