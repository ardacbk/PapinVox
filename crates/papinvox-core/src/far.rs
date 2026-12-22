//! The distant land around the landscape: what the coarse levels of
//! [`crate::lod`] show outside the bounded world.
//!
//! Its ground is the landscape's own ground ([`crate::gen`]'s relief, stream
//! included) plus a *lift* that is zero at the world's edge and grows with
//! the distance from it: rolling country first, then, where a slow mask
//! allows, ridged mountains with snow on their tops. The stream runs on out
//! of the world in a valley the lift leaves alone, and low ground fills with
//! water up to the landscape's water level. Trees stand in loose forests,
//! pines higher up: the landscape's own kinds ([`crate::flora`]), a few
//! shapes of each drawn once in fine cells and coarsened for each level
//! the way the world's own trees are.
//!
//! The renderer and walking collision both regenerate it from the seed.

use crate::alpine;
use crate::flora::{far_tree, FarSpecies, FarTree, FAR_VARIANTS};
use crate::gen::{relief, small_world, stream_at_f, GenParams, Scene, StreamAt};
use crate::lod::FarTerrain;
use crate::material::ids::{
    BARK_BIRCH, BARK_PINE, BARK_PLANE, DIRT, GRASS, GRAVEL, LEAVES, LEAVES_AUTUMN, LEAVES_BIRCH, LEAVES_COPPER, LEAVES_LIME, LEAVES_PINE, LOG, SAND, SANDSTONE,
    SNOW, STONE, WATER,
};
use crate::rng::{hash2, value_noise};
use crate::world::{Brick, Chunk, MaterialId, AIR, BRICK, CELLS_PER_BRICK, CHUNK};
use glam::{IVec2, IVec3, Vec2};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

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
const CROWN_MAX: f32 = 60.0;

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
    species: FarSpecies,
    seed: u32,
}

/// A tree's kind from its hash and the height it grows at: (pine, wood,
/// leaves). Pines take over higher up.
fn kind(h: u32, y: f32, stand: f32) -> (bool, MaterialId, MaterialId) {
    if unit(hash2(h, 3, 0)) < 0.02 + 0.75 * smoothstep(250.0, 850.0, y) + 0.2 * smoothstep(0.70, 0.90, stand) {
        return (true, BARK_PINE, LEAVES_PINE);
    }
    // Neighbouring trees share a growing site, with individual variation
    // at its margins. Groves keep a readable colour mass on the horizon.
    let (wood, leaf) = match ((stand + (unit(hash2(h, 4, 0)) - 0.5) * 0.20) * 100.0) as i32 {
        ..=30 => (BARK_PLANE, LEAVES_COPPER),
        31..=48 => (LOG, LEAVES_AUTUMN),
        49..=65 => (BARK_BIRCH, LEAVES_BIRCH),
        66..=84 => (LOG, LEAVES_LIME),
        _ => (LOG, LEAVES),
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
}

impl Col {
    #[inline]
    fn material(&self, y: i32, water: i32) -> MaterialId {
        if y >= self.h {
            if y < water {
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
    /// Local slots avoid the global cache lock for every overlapping tree.
    models: [[OnceLock<Arc<FarTree>>; FAR_VARIANTS as usize]; FarSpecies::Summer as usize + 1],
}

impl FarLand {
    /// The land around the landscape `p`; None for the other scenes and
    /// for test-sized landscapes.
    pub fn new(p: &GenParams) -> Option<Self> {
        let size = p.size();
        (matches!(p.scene, Scene::Landscape | Scene::Highlands | Scene::Gorge | Scene::Wildwood | Scene::Vale | Scene::Alpine) && !small_world(p))
            .then(|| Self { p: p.clone(), models: Default::default(), size: Vec2::new(size.x as f32, size.z as f32) / p.res as f32 })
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
        if self.p.scene == Scene::Vale {
            // Reserve mountains for sparse ranges. Rounded foothills break up
            // their silhouettes without the repeated terraces of Wildwood.
            let mass = fbm_turned(s ^ 0xC2A7, x / 6200.0 + land * 0.37, z / 6200.0 + hills * 0.26, 4);
            let high = smoothstep(0.45, 0.83, mass);
            return (land - 0.39) * 480.0 + (hills - 0.46) * 151.0 + mass * 220.0 + range * range * high * 1280.0;
        }
        let peaks = if range > 0.0 { ridged(s ^ 0xC2A7, x / 7000.0, z / 7000.0, 5) } else { 0.0 };
        // Broad spurs are cut into benches with sloping lips. Keep the
        // cuts in metres at every resolution so the skyline and collision
        // follow the same rock. High ranges gradually take over the spurs.
        let spur = value_noise(s ^ 0x8EB1, x / 1850.0 + 0.8 * hills, z / 1850.0 - 1.4 * land);
        let benches = 0.33 * smoothstep(0.36, 0.44, spur) + 0.39 * smoothstep(0.52, 0.58, spur) + 0.28 * smoothstep(0.67, 0.71, spur);
        let upland = smoothstep(0.28, 0.62, land + 0.18 * (hills - 0.5));
        (land - 0.45) * 440.0 + (hills - 0.5) * 195.0 + benches * upland * (1.0 - range) * 720.0 + peaks * range * 2540.0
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
        if self.p.scene == Scene::Alpine {
            // A broad valley floor, so the river keeps room between the
            // walls. The river's own small bends must not reach the slopes:
            // there they would cut a row of furrows all the way up.
            let middle = crate::gen::valley_center_z(&self.p, x * self.p.res as f32);
            let floor = smoothstep(130.0, 3200.0, (z - middle).abs());
            return base + alpine::lift(self.p.seed, x, z, self.size * 0.5) * ramp * floor;
        }
        let open = smoothstep(bank, bank + 600.0, across);
        if self.p.scene.woodland() {
            // Keep the forest floor and pools. Only positive uplifts add
            // hills, so distant lowlands never flatten into tidal flats.
            return base + self.lift(x, z).max(0.0) * open * ramp;
        }
        // The starting meadow's small hummocks taper into the larger
        // landforms. Otherwise every ledge gets the same broken rock and
        // grass speckles as a metre-wide stream bank.
        base + (self.lift(x, z) + 0.78 * (145.0 - base)) * ramp * open
    }

    fn stream(&self, x: f32) -> StreamAt {
        stream_at_f(&self.p, x * self.p.res as f32)
    }

    /// Height of the terrain in fine cells under a world-space position.
    pub fn ground_y(&self, x: f32, z: f32) -> f32 {
        let res = self.p.res as f32;
        if self.p.scene.meadows() && self.p.res > 1 {
            let o = Vec2::new(x, z).floor().as_ivec2();
            let h = crate::gen::height_grid(&self.p, o, 1, self.p.res, 1. / res, 0., |x, z, st| self.height(x, z, st));
            return (h[0] * res).round().max(1.);
        }
        let x = x / res;
        (self.height(x, z / res, &self.stream(x)) * res).round().max(1.0)
    }

    fn spacing(&self) -> f32 {
        if self.p.scene.woodland() {
            42.0
        } else {
            TREE_GRID
        }
    }

    /// The tree of square (gx, gz), if one grows there.
    fn tree(&self, gx: i32, gz: i32) -> Option<Tree> {
        let s = self.p.seed;
        let h = hash2(s ^ 0x7EE5, gx, gz);
        let x = (gx as f32 + 0.15 + 0.7 * unit(h)) * self.spacing();
        let z = (gz as f32 + 0.15 + 0.7 * unit(hash2(h, 1, 0))) * self.spacing();
        let outside = self.outside(x, z);
        if outside == 0.0 || (!self.p.scene.woodland() && outside < 80.0) {
            return None; // the generated box owns its own trees
        }
        if unit(hash2(h, 2, 0)) >= self.woods(x, z) {
            return None;
        }
        let st = self.stream(x);
        let y = self.height(x, z, &st);
        if !self.tree_ground(x, z, y) {
            return None;
        }
        let next = if self.p.scene.woodland() { self.stream(x + 15.0) } else { st };
        let slope = (self.height(x + 15.0, z, &next) - y).abs().max((self.height(x, z + 15.0, &st) - y).abs()) / 15.0;
        let alpine = self.p.scene == Scene::Alpine;
        if slope > if alpine { 0.55 + 0.6 * unit(hash2(h, 5, 0)) } else { 0.75 } {
            return None;
        }
        if alpine {
            // conifers everywhere, alone near the tree line; broad crowns
            // fill the valleys
            let pick = unit(hash2(h, 3, 0));
            let pines = 0.54 + 0.46 * smoothstep(300.0, 950.0, y) + 0.3 * (value_noise(s ^ 0x1EAF, x / 720.0, z / 720.0) - 0.5);
            let species = if pick < pines {
                FarSpecies::Pine
            } else if pick > 0.97 {
                FarSpecies::Birch
            } else {
                FarSpecies::Summer
            };
            // (variant 3 of the broad crowns is the lighter one: a few)
            let seed = if species == FarSpecies::Summer && h % 4 == 3 && unit(hash2(h, 6, 0)) > 0.15 { h - 2 } else { h };
            return Some(Tree { x, z, y, species, seed });
        }
        let stand = value_noise(s ^ 0x1EAF, x / 720.0, z / 720.0);
        let species = match kind(h, y, stand).2 {
            LEAVES_PINE => FarSpecies::Pine,
            LEAVES_BIRCH => FarSpecies::Birch,
            _ if self.p.scene.woodland() => FarSpecies::Woodland,
            LEAVES_AUTUMN => FarSpecies::Maple,
            LEAVES_COPPER => FarSpecies::Copper,
            LEAVES_LIME => FarSpecies::Lime,
            _ => FarSpecies::Oak,
        };
        Some(Tree { x, z, y, species, seed: h })
    }

    /// The share of squares with a tree at (x, z): loose woods and open
    /// country between them.
    fn woods(&self, x: f32, z: f32) -> f32 {
        if self.p.scene == Scene::Alpine {
            // closed woods with glades: the meadow's own density at the
            // world's edge, thicker towards the slopes
            let edge = crate::flora::vale_density(crate::rng::fbm(self.p.seed ^ 0xf0e5, x / 220., z / 220., 3));
            let wide = 0.05 + 0.9 * smoothstep(0.34, 0.50, fbm_turned(self.p.seed ^ 0xA1B0, x / 1500.0, z / 1500.0, 4));
            return edge + (wide - edge) * smoothstep(100.0, 1500.0, self.outside(x, z));
        }
        if self.p.scene == Scene::Vale {
            return crate::flora::vale_density(crate::rng::fbm(self.p.seed ^ 0xf0e5, x / 220., z / 220., 3));
        }
        if self.p.scene.woodland() {
            return 0.52 + 0.42 * value_noise(self.p.seed ^ 0xf0e5, x / 220.0, z / 220.0);
        }
        smoothstep(0.42, 0.62, fbm_turned(self.p.seed ^ 0xF0E5, x / 3000.0, z / 3000.0, 3)) * 0.85 + 0.03
    }

    /// Can a tree grow on ground `y` high at (x, z)? Not in or by the water,
    /// not above the tree line.
    fn tree_ground(&self, x: f32, z: f32, y: f32) -> bool {
        let line =
            if self.p.scene == Scene::Alpine { alpine::TREE_LINE } else { TREE_LINE } + (value_noise(self.p.seed ^ 0x7E1, x / 500.0, z / 500.0) - 0.5) * 300.0;
        y >= self.p.water_level as f32 + 4.0 && y <= line
    }

    /// Trees reaching the box from `lo` to `hi` (x, z).
    fn trees_over(&self, lo: Vec2, hi: Vec2) -> Vec<Tree> {
        let g0 = ((lo - CROWN_MAX) / self.spacing()).floor().as_ivec2();
        let g1 = ((hi + CROWN_MAX) / self.spacing()).floor().as_ivec2();
        let mut out = vec![];
        for gz in g0.y..=g1.y {
            for gx in g0.x..=g1.x {
                out.extend(self.tree(gx, gz));
            }
        }
        out
    }

    /// The ground of the column of level cells at (`x`, `z`) (centre, 10 cm
    /// units) with the heights around it, in cells `cell` units wide.
    fn col(&self, x: f32, z: f32, h: f32, around: [f32; 4], cell: f32) -> Col {
        let s = self.p.seed;
        let wl = self.p.water_level as f32;
        let slope = (around[0] - around[1]).abs().max((around[2] - around[3]).abs()) / (2.0 * cell);
        let cells = ((h / cell).round() as i32).max(1);
        let snowy = || h > SNOW_LINE - 200.0 && h > SNOW_LINE + (value_noise(s ^ 0x5A0, x / 600.0, z / 600.0) - 0.5) * 400.0;
        let (top, sub) = if self.p.scene == Scene::Alpine {
            self.alpine_ground(x, z, h, slope)
        } else if self.p.scene.woodland() {
            if cells < (wl / cell).round() as i32 {
                (SAND, SAND)
            } else if snowy() {
                (SNOW, STONE)
            } else if crate::gen::wildwood_rock(around, cell) || h > TREE_LINE {
                (STONE, STONE)
            } else {
                (GRASS, DIRT)
            }
        } else if h <= wl + 3.0 {
            (SAND, SAND)
        } else if slope > 0.65 && h < TREE_LINE && self.outside(x, z) > RAMP.0 + 140.0 && h > wl + 36.0 {
            (SANDSTONE, SANDSTONE)
        } else if slope > 1.0 {
            (STONE, STONE)
        } else if snowy() {
            (SNOW, STONE)
        } else if (self.p.scene == Scene::Gorge && (132.0..TREE_LINE).contains(&h))
            || (self.p.scene == Scene::Highlands && h >= 175.0 && self.outside(x, z) < RAMP.0)
        {
            (STONE, DIRT)
        } else if h > TREE_LINE && slope > 0.5 {
            (GRAVEL, STONE)
        } else if slope > 0.45 && value_noise(s ^ 0x570, x / 90.0, z / 90.0) > 0.72 {
            (STONE, STONE)
        } else {
            (GRASS, DIRT)
        };
        let depth = if sub == SANDSTONE { 42.0 } else { 6.0 };
        let sub_lo = cells - 1 - ((depth / cell).ceil() as i32).max(1);
        Col { h: cells, top, sub, sub_lo }
    }
}

impl FarLand {
    /// What lies on a mountain side: the steeper, the barer. Turf in the
    /// valleys, brown earth and scree on the slopes, rock where nothing
    /// holds, and snow that begins lower where it can lie.
    fn alpine_ground(&self, x: f32, z: f32, h: f32, slope: f32) -> (MaterialId, MaterialId) {
        let s = self.p.seed;
        let wl = self.p.water_level as f32;
        if h < wl {
            return (SAND, SAND);
        }
        let patch = value_noise(s ^ 0x5A0, x / 420.0, z / 420.0) - 0.5;
        let fine = value_noise(s ^ 0x5A1, x / 61.0, z / 61.0) - 0.5;
        // Snow clings to all but the steepest faces high up; its lower edge
        // runs down the hollows and stops at the ribs.
        if h > alpine::SNOW_LINE + (slope - 0.9) * 420.0 + patch * 460.0 + fine * 300.0 {
            return if slope > 2.5 + 0.8 * fine { (STONE, STONE) } else { (SNOW, STONE) };
        }
        let high = smoothstep(alpine::TREE_LINE - 500.0, alpine::TREE_LINE + 250.0, h);
        // bare rock higher up, earth on the slopes under it
        if slope > 1.75 - 0.2 * high + 0.5 * fine + 0.7 * patch {
            return (STONE, STONE);
        }
        let bare = slope + 0.45 * patch + 0.35 * fine + 0.4 * high;
        // (the first slopes round the world keep its turf)
        let turf = 0.80 + 0.5 * (1.0 - smoothstep(wl + 40.0, wl + 260.0, h));
        if bare > turf {
            (DIRT, STONE)
        } else {
            (GRASS, DIRT)
        }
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
    /// Draw `t` into a column of level cells (`2^shift` fine cells wide)
    /// whose corner cell is `o` (x, z, in cells): its shape at that level,
    /// mirrored after its seed, into the air there.
    fn draw_tree(&self, t: &Tree, chunks: &mut [Option<Chunk>], cy0: i32, o: IVec2, shift: u32) {
        let res = self.p.res as f32;
        let which = t.seed % FAR_VARIANTS;
        let model = self.models[t.species as usize][which as usize].get_or_init(|| far_tree(t.species, which, self.p.res));
        let Some(lv) = model.levels.get(shift as usize) else { return };
        let size = (1 << shift) as f32;
        let base = IVec3::new(((t.x * res).floor() as i32) >> shift, (t.y * res / size).round() as i32, ((t.z * res).floor() as i32) >> shift);
        let (mx, mz) = ((t.seed >> 20) & 1 == 1, (t.seed >> 21) & 1 == 1);
        let (y_lo, y_hi) = (cy0 * CHUNK, (cy0 + chunks.len() as i32) * CHUNK);
        let first = if mz { base.z - o.y - lv.lo.z - CHUNK } else { o.y - base.z - lv.lo.z };
        let first_y = base.y + lv.lo.y;
        let left = if mx { base.x - o.x - CHUNK } else { o.x - base.x };
        let right = left + CHUNK;
        for iz in first.max(0)..(first + CHUNK).min(lv.zs) {
            let [min_x, max_x, min_y, max_y] = lv.slices[iz as usize];
            if max_x <= left || min_x >= right {
                continue;
            }
            let rz = lv.lo.z + iz;
            let z = base.z + if mz { -1 - rz } else { rz } - o.y;
            for iy in (y_lo - first_y).max(min_y)..(y_hi - first_y).min(max_y) {
                let y = first_y + iy;
                let k = (iy + lv.ys * iz) as usize;
                for &(x0, x1, m) in &lv.runs[lv.rows[k] as usize..lv.rows[k + 1] as usize] {
                    if i32::from(x1) <= left {
                        continue;
                    }
                    if i32::from(x0) >= right {
                        break;
                    }
                    let (x0, x1) = if mx { (-(x1 as i32), -(x0 as i32)) } else { (x0 as i32, x1 as i32) };
                    put_row(chunks, cy0, base.x + x0 - o.x, base.x + x1 - o.x, y, z, m);
                }
            }
        }
    }
}

impl FarTerrain for FarLand {
    fn hollow(&self, cx: i32, cz: i32) -> Option<i32> {
        let caves = crate::caves::Caves::new(&self.p)?;
        // the lowest ground over the column, less what falls between samples
        let res = self.p.res as f32;
        let o = Vec2::new(cx as f32, cz as f32) * CHUNK as f32 / res;
        let side = CHUNK as f32 / res;
        let ground = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)]
            .iter()
            .map(|&(u, v)| {
                let (x, z) = (o.x + u * side, o.y + v * side);
                self.height(x, z, &self.stream(x))
            })
            .fold(f32::MAX, f32::min);
        caves.lowest(cx, cz, ((ground - 30.0) * res) as i32)
    }

    fn column(&self, shift: u32, cx: i32, cz: i32, cy: Range<i32>) -> Vec<Option<Arc<Chunk>>> {
        let res = self.p.res as f32;
        let cell = (1 << shift) as f32 / res;
        let o = IVec2::new(cx, cz) * CHUNK;
        // heights at the cell centres, one cell more on every side (slopes).
        // The ground has no detail under a metre or so: it is sampled every
        // `step` cells on a lattice shared by all columns of the level, and
        // the cells between are interpolated.
        const N: usize = CHUNK as usize + 2;
        let fine = self.p.scene.woodland() && shift == 0;
        let centre = if fine { 0.0 } else { 0.5 };
        let step = if fine {
            if self.p.scene.meadows() {
                self.p.res
            } else {
                1
            }
        } else {
            let span = ((12.0 / cell) as i32).clamp(2, 8);
            1 << (31 - span.leading_zeros())
        };
        let hs = crate::gen::height_grid(&self.p, o - IVec2::ONE, N, step, cell, centre, |x, z, st| self.height(x, z, st));
        let mut cols = vec![Col { h: 0, top: AIR, sub: AIR, sub_lo: 0 }; (CHUNK * CHUNK) as usize];
        // A vertical stack of bricks shares one ground-height interval.
        let mut bounds = [(i32::MAX, i32::MIN); 16];
        for lz in 0..CHUNK as usize {
            for lx in 0..CHUNK as usize {
                let k = (lx + 1) + (lz + 1) * N;
                let (x, z) = (((o.x + lx as i32) as f32 + 0.5) * cell, ((o.y + lz as i32) as f32 + 0.5) * cell);
                let col = self.col(x, z, hs[k], [hs[k + 1], hs[k - 1], hs[k + N], hs[k - N]], cell);
                let (deep, top) = &mut bounds[lx / BRICK as usize + 4 * (lz / BRICK as usize)];
                *deep = (*deep).min(col.sub_lo.min(col.h - 1));
                *top = (*top).max(col.h);
                cols[lx + lz * CHUNK as usize] = col;
            }
        }
        let water = (self.p.water_level as f32 / cell).round() as i32;
        let lowest = bounds.iter().map(|b| b.0).min().unwrap();
        let highest = bounds.iter().map(|b| b.1).max().unwrap().max(water);
        let mut chunks: Vec<Option<Chunk>> = cy
            .clone()
            .map(|cy| {
                let y0 = cy * CHUNK;
                if y0 >= highest {
                    return None;
                }
                if y0 + CHUNK <= lowest {
                    return Some(Chunk::uniform(STONE));
                }
                let mut ch = Chunk::default();
                let mut any = false;
                for bz in 0..4 {
                    for bx in 0..4 {
                        let (deep, hmax) = bounds[(bx + 4 * bz) as usize];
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
        // the caves of the fine cells, before the trees whose roots fill them
        if let Some(caves) = crate::caves::Caves::new(&self.p).filter(|_| shift == 0) {
            for (cy, slot) in cy.clone().zip(chunks.iter_mut()) {
                let Some(ch) = slot else { continue };
                caves.carve(IVec3::new(cx, cy, cz), |lx, lz| cols[(lx + lz * CHUNK) as usize].h, ch);
            }
        }
        if self.p.trees {
            let lo = o.as_vec2() * cell;
            for t in self.trees_over(lo - cell, lo + Vec2::splat((CHUNK + 1) as f32 * cell)) {
                self.draw_tree(&t, &mut chunks, cy.start, o, shift);
            }
        }
        chunks
            .into_iter()
            .map(|ch| {
                let mut ch = ch?;
                ch.compact();
                Some(ch.shared())
            })
            .collect()
    }

    fn top(&self, lo: IVec2, hi: IVec2) -> i32 {
        let res = self.p.res as f32;
        let (lo, hi) = (lo.as_vec2() / res, hi.as_vec2() / res);
        let far = [lo, hi, Vec2::new(lo.x, hi.y), Vec2::new(hi.x, lo.y)].iter().map(|c| self.outside(c.x, c.y)).fold(0.0, f32::max);
        let relief_max = if self.p.scene.woodland() { self.p.water_level as f32 + 132.0 } else { RELIEF_MAX };
        let top = relief_max + smoothstep(RAMP.0, RAMP.1, far) * if self.p.scene == Scene::Alpine { alpine::LIFT_MAX } else { LIFT_MAX } + TREE_MAX + 10.0;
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
        assert!(
            trees.len() > 100 && trees.iter().any(|t| t.species == FarSpecies::Pine) && trees.iter().any(|t| t.species != FarSpecies::Pine),
            "{} trees",
            trees.len()
        );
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

    #[test]
    fn woodland_continues_across_all_four_sides() {
        for scene in [Scene::Wildwood, Scene::Vale, Scene::Alpine] {
            let p = GenParams { scene, bridge: false, ..Default::default() };
            let land = FarLand::new(&p).unwrap();
            let end = p.size().x as f32;
            for (lo, hi) in [
                (Vec2::new(-180.0, 0.0), Vec2::new(0.0, end)),
                (Vec2::new(end, 0.0), Vec2::new(end + 180.0, end)),
                (Vec2::new(0.0, -180.0), Vec2::new(end, 0.0)),
                (Vec2::new(0.0, end), Vec2::new(end, end + 180.0)),
            ] {
                let trees = land.trees_over(lo, hi);
                assert!(trees.iter().any(|t| land.outside(t.x, t.z) < 80.0
                    && land.outside(t.x, t.z) > 0.0
                    && t.x >= lo.x
                    && t.x <= hi.x
                    && t.z >= lo.y
                    && t.z <= hi.y));
            }
            for x in [-3000.0, -700.0, -100.0, 800.0, 4000.0] {
                for h in [96.0, 97.0, 140.0, 380.0] {
                    assert_eq!(land.col(x, 200.0, h, [h; 4], 1.0).top, GRASS);
                    assert_eq!(land.col(x, 200.0, h, [h - 2.0, h + 2.0, h, h], 1.0).top, STONE);
                }
            }
        }
    }

    #[test]
    fn groves_share_species_and_exposed_beds_survive_coarsening() {
        let far = FarLand::new(&GenParams::default()).unwrap();
        let mut copper = 0;
        let mut birch = 0;
        for i in 0..128 {
            let seed = hash2(42, i, 3);
            copper += usize::from(kind(seed, 190.0, 0.14).2 == LEAVES_COPPER);
            birch += usize::from(kind(seed, 190.0, 0.57).2 == LEAVES_BIRCH);
        }
        assert!(copper > 100 && birch > 85, "copper {copper}, birch {birch}");
        for cell in [1.0, 4.0, 16.0] {
            let h = 600.0;
            let face = far.col(-3500.0, 2600.0, h, [h + cell, h - cell, h, h], cell);
            assert_eq!(face.material(face.h - 1, 0), SANDSTONE);
            assert_eq!(face.material(face.h - 2, 0), SANDSTONE);
            let meadow = far.col(-3500.0, 2600.0, h, [h; 4], cell);
            assert_eq!(meadow.material(meadow.h - 1, 0), GRASS);
        }
    }

    /// Compare the clipped traversal with every row of the original
    /// model, including all mirrors and columns away from the trunk.
    #[test]
    fn a_cropped_tree_agrees_with_the_full_model() {
        let far = FarLand::new(&GenParams::default()).unwrap();
        let model = far_tree(FarSpecies::Pine, 0, 1);
        for (shift, level) in model.levels.iter().take(3).enumerate() {
            for mirror in 0..4 {
                let t = Tree { x: 0., y: 0., z: 0., species: FarSpecies::Pine, seed: mirror << 20 };
                let m = |p: i32, k| if mirror & k != 0 { -1 - p } else { p };
                for o in [IVec2::new(-12, -12), IVec2::new(-40, 0), IVec2::new(0, 4)] {
                    let mut expected = vec![None; 3];
                    let mut got = expected.clone();
                    far.draw_tree(&t, &mut got, 0, o, shift as u32);
                    for (i, row) in level.rows.windows(2).enumerate() {
                        let y = level.lo.y + i as i32 % level.ys;
                        let z = m(level.lo.z + i as i32 / level.ys, 2) - o.y;
                        for &(x0, x1, mat) in &level.runs[row[0] as usize..row[1] as usize] {
                            let a = m(x0 as i32, 1) - o.x;
                            let b = m(x1 as i32 - 1, 1) - o.x;
                            put_row(&mut expected, 0, a.min(b), a.max(b) + 1, y, z, mat);
                        }
                    }
                    for (a, b) in expected.iter().zip(&got) {
                        assert!(
                            match (a, b) {
                                (None, None) => true,
                                (Some(a), Some(b)) => (0..64).all(|s| a.brick(s) == b.brick(s)),
                                _ => false,
                            },
                            "level {shift} mirror {mirror} origin {o}"
                        );
                    }
                }
            }
        }
    }

    /// Far trees are the landscape's kinds, they fit the bounds the far
    /// land is planned with, and each level is the one under it coarsened.
    #[test]
    fn far_trees_fit_their_bounds_and_agree_across_levels() {
        for res in [1, 4] {
            for species in [
                FarSpecies::Pine,
                FarSpecies::Birch,
                FarSpecies::Oak,
                FarSpecies::Maple,
                FarSpecies::Copper,
                FarSpecies::Lime,
                FarSpecies::Woodland,
                FarSpecies::Summer,
            ] {
                for v in 0..FAR_VARIANTS {
                    let t = std::time::Instant::now();
                    let tree = far_tree(species, v, res);
                    let fine = &tree.levels[0];
                    let wide = fine.lo.x.min(fine.lo.z).abs().max(fine.lo.x + fine.runs.iter().map(|r| r.1 as i32 - fine.lo.x).max().unwrap_or(0));
                    let tall = fine.lo.y + fine.ys;
                    println!(
                        "res {res} {species:?} {v}: {} runs, {:.1} m wide, {:.1} m tall, {:.0} ms",
                        fine.runs.len(),
                        wide as f32 / (10.0 * res as f32),
                        tall as f32 / (10.0 * res as f32),
                        t.elapsed().as_secs_f32() * 1000.0
                    );
                    assert!((wide as f32) < CROWN_MAX * res as f32, "{species:?} {v} at res {res}: {wide} cells from its trunk");
                    assert!((tall as f32) < TREE_MAX * res as f32, "{species:?} {v} at res {res}: {tall} cells tall");
                    let count = |r: &crate::flora::Runs, m: MaterialId| r.runs.iter().filter(|x| x.2 == m).map(|x| (x.1 - x.0) as usize).sum::<usize>();
                    let leaf = match species {
                        FarSpecies::Pine => LEAVES_PINE,
                        FarSpecies::Birch => LEAVES_BIRCH,
                        FarSpecies::Oak => LEAVES,
                        FarSpecies::Maple => LEAVES_AUTUMN,
                        FarSpecies::Copper => LEAVES_COPPER,
                        FarSpecies::Lime => LEAVES_LIME,
                        FarSpecies::Summer => [LEAVES, LEAVES, LEAVES, LEAVES_LIME][(v % 4) as usize],
                        FarSpecies::Woodland => [LEAVES_LIME, LEAVES_COPPER, LEAVES_AUTUMN, LEAVES][(v % 4) as usize],
                    };
                    // a crown at every level whose cells are under a quarter of the tree
                    for (k, lv) in tree.levels.iter().enumerate().filter(|(k, _)| 4 << k <= tall) {
                        assert!(count(lv, leaf) > 0, "{species:?} {v} at res {res}, level {k}: no leaves");
                    }
                    assert!(count(fine, leaf) > 1000, "{species:?}: {} leaves", count(fine, leaf));
                }
            }
        }
    }

    /// The stream's small bends stay on the valley floor. Carried up the
    /// slopes by the height's distance from the stream they cut a row of
    /// furrows into every mountain side.
    #[test]
    fn valley_walls_do_not_repeat_the_streams_bends() {
        let mut p = GenParams { scene: Scene::Alpine, bridge: false, ..GenParams::default() };
        for seed in [1337, 7, 90210] {
            p.seed = seed;
            let far = FarLand::new(&p).unwrap();
            let home = far.size * 0.5;
            for x in (-9000..9000).step_by(150) {
                let x = x as f32 + 0.5;
                let st = far.stream(x);
                for side in [-1.0, 1.0] {
                    let z = crate::gen::valley_center_z(&p, x) + side * 1500.0;
                    if far.outside(x, z) < RAMP.1 {
                        continue;
                    }
                    // half way up the walls the lift is a fixed share of the
                    // mountains, wherever the stream itself swings to
                    let lift = far.height(x, z, &st) - relief(&p, x, z, &st);
                    let whole = alpine::lift(seed, x, z, home);
                    let share = smoothstep(130.0, 3200.0, 1500.0);
                    assert!((lift - whole * share).abs() < 0.5, "seed {seed} at {x}, {z}: {lift} of {whole}");
                }
            }
        }
    }
}
