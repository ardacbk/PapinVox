//! Seeded, versioned terrain generator.
//!
//! Generation depends only on (seed, generator version, global coordinates),
//! so chunk load order never changes the result.

use crate::flora::Flora;
use crate::material::ids::*;
use crate::rng::{fbm, hash2};
use crate::world::{Brick, Chunk, EditShape, MaterialId, World, BRICK, CELLS_PER_BRICK, CHUNK};
use glam::{IVec2, IVec3};

pub const GENERATOR_VERSION: u32 = 13; // v13: the Alpine scene, other cells unchanged. v12: optional caves ([`GenParams::caves`]), stored in saves, other cells unchanged. v11: Silver Vale. v10: Wildwood. v9: Ember Gorge, earlier scenes unchanged; v8: optional highlands, all v7 scenes unchanged; v7: broad-leaved forest trees 8-11 m tall with hundreds of flat lobed leaf clusters on bark twigs, lime leaves; v6: leaf masses with lobes and bays instead of balls; v5: old plane trees (some hollow) and willows by the water; v4: the stream's course, width and banks from the seed, warped hills, maples by growth form; v3: flora

#[derive(Clone, Debug)]
pub struct GenParams {
    pub seed: u32,
    /// World size in chunks (X, Y, Z). Default 20×10×20 = 64×32×64 m at 10 cm cells.
    pub chunks: IVec3,
    /// Water surface height in 10 cm units (cells = `water_level · res`).
    pub water_level: i32,
    /// Resolution: cells per 10 cm (1 = 10 cm, 2 = 5 cm, 4 = 2.5 cm cells).
    /// Shapes are defined in 10 cm units, so the same landscape is generated
    /// at every resolution; res 1 reproduces generator v2 exactly.
    pub res: i32,
    pub trees: bool,
    pub bridge: bool,
    /// Which world to build: the default landscape or the acceptance scene.
    pub scene: Scene,
    /// Winding tunnels through the rock that open here and there in a
    /// hillside ([`crate::caves`]), in the built-in landscapes. Off by
    /// default, so older worlds keep their ground.
    pub caves: bool,
}

/// Generated world kind. Saves store it, so a checkpoint regenerates the
/// same base terrain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scene {
    /// Hills, a stream, trees and a bridge.
    #[default]
    Landscape,
    /// A river between stepped rock shelves and spring-fed tarns.
    Highlands,
    /// Autumn woods along a river with recessed coves and rocky bluffs.
    Gorge,
    /// Forest pools between weathered rock towers.
    Wildwood,
    /// Rolling woodland with sheltered building sites and snowy uplands.
    Vale,
    /// A wooded valley among high, snow-capped mountains (`alpine.rs`).
    Alpine,
    /// The acceptance scene: a reservoir dammed off from a channel that
    /// leads to an empty basin, with a plank walkway on a single post.
    Acceptance,
    /// The terraced forest of `assets/material_forest.vox` (a MagicaVoxel model
    /// of 5 cm cells): coloured tree tops, flowers and a path, no water.
    Forest,
    /// Trees in a row on flat ground for comparing their shapes
    /// ([`crate::flora::SPECIMENS`]); `bare`: without leaves.
    Specimens { bare: bool },
    /// Built by code, not by a generator: nothing is regenerated, so a
    /// checkpoint holds every chunk ([`crate::save::write_checkpoint`]).
    Stored,
    /// A game's own generator, registered with [`register_generator`]
    /// (`slot` is its place in the registration order).
    Custom { slot: u8 },
}

/// A game's own terrain: chunks as a pure function of the generator
/// parameters (seed, voxel size, world size) and the chunk coordinates, so
/// chunks can be made in any order and on any thread, and a save only stores
/// what changed since. Register it with [`register_generator`] and build the
/// world with [`generate_world`] from the [`GenParams`] it returns.
pub trait Generator: Send + Sync {
    /// Stable key, ASCII letters, digits and '_': saves refer to the
    /// generator by it.
    fn key(&self) -> &str;
    /// Raise it whenever what the generator makes changes: a save made with
    /// another version is refused, as its base terrain would not match.
    fn version(&self) -> u32;
    /// The chunk at chunk coordinates `c` (its cells start at `c * CHUNK`).
    /// [`chunk_from_fn`] builds one from a function of the cell.
    fn chunk(&self, p: &GenParams, c: IVec3) -> Chunk;

    /// Structures spanning chunks, in global cells, drawn over the base
    /// terrain in list order. Air carves holes. Return the same list for
    /// the same parameters even when only one chunk is regenerated.
    /// Raise the generator's version when its decorations change.
    fn decorations(&self, _p: &GenParams) -> Vec<(EditShape, MaterialId)> {
        Vec::new()
    }
}

/// Bin shapes once per request. Each worker only writes its own chunk,
/// including when a save asks for a subset of the original terrain.
fn decoration_bins(p: &GenParams, g: &dyn Generator) -> crate::fasthash::FastMap<IVec3, Vec<(EditShape, MaterialId)>> {
    let mut bins = crate::fasthash::FastMap::default();
    for (shape, material) in g.decorations(p) {
        let (min, max) = shape.bounds();
        let lo = min.max(IVec3::ZERO);
        let hi = max.min(p.chunks * CHUNK);
        if !lo.cmplt(hi).all() {
            continue;
        }
        let first = lo / CHUNK;
        let last = (hi - IVec3::ONE) / CHUNK;
        for z in first.z..=last.z {
            for y in first.y..=last.y {
                for x in first.x..=last.x {
                    bins.entry(IVec3::new(x, y, z)).or_insert_with(Vec::new).push((shape, material));
                }
            }
        }
    }
    bins
}

fn decorate(chunk: &mut Chunk, origin: IVec3, shapes: &[(EditShape, MaterialId)]) {
    for &(shape, material) in shapes {
        let (min, max) = shape.bounds();
        let lo = min.max(origin);
        let hi = max.min(origin + IVec3::splat(CHUNK));
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let q = IVec3::new(x, y, z);
                    if shape.contains(q) {
                        chunk.set(q - origin, material);
                    }
                }
            }
        }
    }
    chunk.compact();
}

static GENERATORS: std::sync::RwLock<Vec<std::sync::Arc<dyn Generator>>> = std::sync::RwLock::new(Vec::new());

/// Add a generator and return the scene that builds with it. Register
/// generators at start-up, before a save is loaded; registering the same key
/// again returns the scene it already has.
pub fn register_generator(g: impl Generator + 'static) -> Result<Scene, String> {
    let key = g.key().to_string();
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(format!("generator key '{key}' must be ASCII letters, digits and '_'"));
    }
    let mut all = GENERATORS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = all.iter().position(|o| o.key() == key) {
        return Ok(Scene::Custom { slot: i as u8 });
    }
    if all.len() >= 64 {
        return Err("at most 64 generators can be registered".into());
    }
    all.push(std::sync::Arc::new(g));
    Ok(Scene::Custom { slot: (all.len() - 1) as u8 })
}

/// The registered generator of a scene.
pub fn generator(scene: Scene) -> Option<std::sync::Arc<dyn Generator>> {
    let Scene::Custom { slot } = scene else { return None };
    GENERATORS.read().unwrap_or_else(|e| e.into_inner()).get(slot as usize).cloned()
}

/// The scene of the registered generator with this key.
pub fn generator_scene(key: &str) -> Option<Scene> {
    GENERATORS.read().unwrap_or_else(|e| e.into_inner()).iter().position(|g| g.key() == key).map(|i| Scene::Custom { slot: i as u8 })
}

/// What [`chunk_from_fn`] does with one 8³ brick.
pub enum BrickFill<C> {
    /// The whole brick is this material: no cell is asked.
    Uniform(MaterialId),
    /// Ask for every cell, with what was worked out for the brick (ground
    /// heights of its columns, say).
    Cells(C),
}

/// A chunk from a function of the global cell. `brick` is asked first for
/// every 8³ brick (its minimum corner): [`BrickFill::Uniform`] fills it
/// without asking `cell`, which keeps air above the ground and solid rock
/// below it cheap at fine voxel sizes; [`BrickFill::Cells`] hands what it
/// computed once for the brick to `cell` for each of its 512 cells.
pub fn chunk_from_fn<C>(c: IVec3, brick: impl Fn(IVec3) -> BrickFill<C>, cell: impl Fn(&C, IVec3) -> MaterialId) -> Chunk {
    let mut chunk = Chunk::default();
    let base = c * CHUNK;
    for bz in 0..4 {
        for by in 0..4 {
            for bx in 0..4 {
                let o = base + IVec3::new(bx, by, bz) * BRICK;
                let slot = (bx + by * 4 + bz * 16) as usize;
                let ctx = match brick(o) {
                    BrickFill::Uniform(m) => {
                        if m != AIR {
                            *chunk.brick_mut(slot) = Brick::Uniform(m);
                        }
                        continue;
                    }
                    BrickFill::Cells(ctx) => ctx,
                };
                let mut d = Box::new([AIR; CELLS_PER_BRICK]);
                for lz in 0..BRICK {
                    for ly in 0..BRICK {
                        for lx in 0..BRICK {
                            d[(lx + ly * BRICK + lz * BRICK * BRICK) as usize] = cell(&ctx, o + IVec3::new(lx, ly, lz));
                        }
                    }
                }
                let mut b = Brick::Mixed(d);
                b.compact();
                *chunk.brick_mut(slot) = b;
            }
        }
    }
    chunk.compact();
    chunk
}

impl Scene {
    /// Whether the scene's ground can hold caves ([`GenParams::caves`]):
    /// the landscapes, not the made scenes.
    pub fn has_caves(self) -> bool {
        matches!(self, Self::Landscape | Self::Highlands | Self::Gorge | Self::Wildwood | Self::Vale | Self::Alpine)
    }

    /// Scenes sharing the woodland river, vegetation and rock rules.
    pub fn woodland(self) -> bool {
        matches!(self, Self::Wildwood | Self::Vale | Self::Alpine)
    }

    /// Scenes that begin on the broad meadow terraces by a stream
    /// ([`vale_landing`]).
    pub fn meadows(self) -> bool {
        matches!(self, Self::Vale | Self::Alpine)
    }

    pub fn id(self) -> u8 {
        match self {
            Scene::Landscape => 0,
            Scene::Acceptance => 1,
            Scene::Forest => 2,
            Scene::Specimens { bare: false } => 3,
            Scene::Specimens { bare: true } => 4,
            Scene::Stored => 5,
            Scene::Highlands => 6,
            Scene::Gorge => 7,
            Scene::Wildwood => 8,
            Scene::Vale => 9,
            Scene::Alpine => 10,
            Scene::Custom { slot } => 64 + slot.min(63),
        }
    }
    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Scene::Landscape),
            1 => Some(Scene::Acceptance),
            2 => Some(Scene::Forest),
            3 => Some(Scene::Specimens { bare: false }),
            4 => Some(Scene::Specimens { bare: true }),
            5 => Some(Scene::Stored),
            6 => Some(Scene::Highlands),
            7 => Some(Scene::Gorge),
            8 => Some(Scene::Wildwood),
            9 => Some(Scene::Vale),
            10 => Some(Scene::Alpine),
            64..=127 => Some(Scene::Custom { slot: id - 64 }),
            _ => None,
        }
    }
}

/// Boxes of the acceptance scene, in cells, half-open `[min, max)`.
#[derive(Clone, Copy, Debug)]
pub struct AcceptanceLayout {
    /// Ground surface height (cells below are solid).
    pub ground: i32,
    pub reservoir: (IVec3, IVec3),
    /// Water level in the reservoir.
    pub reservoir_level: i32,
    /// Stone wall between the reservoir and the channel; dig it to open the channel.
    pub dam: (IVec3, IVec3),
    pub channel: (IVec3, IVec3),
    pub basin: (IVec3, IVec3),
    /// Plank walkway over the channel, touching nothing but the post.
    pub deck: (IVec3, IVec3),
    /// The walkway's only support, standing on the channel floor.
    pub post: (IVec3, IVec3),
}

impl AcceptanceLayout {
    /// Layout at `res` cells per 10 cm (sizes are defined in 10 cm units).
    pub fn at_res(r: i32) -> Self {
        let b = |x0, y0, z0, x1, y1, z1| (IVec3::new(x0, y0, z0) * r, IVec3::new(x1, y1, z1) * r);
        Self {
            ground: 40 * r,
            reservoir: b(4, 12, 12, 36, 40, 52),
            reservoir_level: 38 * r,
            dam: b(36, 26, 28, 40, 40, 36),
            channel: b(40, 26, 28, 100, 40, 36),
            basin: b(100, 4, 8, 124, 40, 56),
            deck: b(60, 40, 29, 72, 41, 35),
            post: b(65, 26, 31, 67, 40, 33),
        }
    }
}

impl Default for GenParams {
    fn default() -> Self {
        Self { seed: 1337, chunks: IVec3::new(20, 10, 20), water_level: 96, res: 1, trees: true, bridge: true, scene: Scene::Landscape, caves: false }
    }
}

impl GenParams {
    /// The default landscape at `res` cells per 10 cm, same physical size.
    pub fn at_res(res: i32) -> Self {
        let d = Self::default();
        Self { chunks: d.chunks * res, res, ..d }
    }

    /// The acceptance scene at `res` (12.8 × 6.4 × 6.4 m).
    pub fn acceptance(res: i32) -> Self {
        Self { chunks: IVec3::new(4, 2, 2) * res, res, trees: false, bridge: false, scene: Scene::Acceptance, water_level: 38, ..Self::default() }
    }

    /// The forest scene at `res` (12.8 × 6.4 × 6.4 m, the model is 5.6 m high).
    pub fn forest(res: i32) -> Self {
        Self { chunks: IVec3::new(4, 2, 2) * res, res, trees: false, bridge: false, scene: Scene::Forest, water_level: 0, ..Self::default() }
    }

    /// A world of `chunks` made by a registered generator's `scene` (see
    /// [`register_generator`]), at `res` cells per 10 cm.
    pub fn custom(scene: Scene, seed: u32, chunks: IVec3, res: i32) -> Self {
        Self { seed, chunks, res, trees: false, bridge: false, scene, water_level: 0, caves: false }
    }

    /// The specimen row at `res`: 18 trees 7–13 m apart on flat ground, 12.8 m
    /// deep, 19.2 m high.
    pub fn specimens(res: i32, bare: bool) -> Self {
        let cx = (crate::flora::specimen_row() + CHUNK - 1) / CHUNK;
        Self { chunks: IVec3::new(cx, 6, 4) * res, res, trees: true, bridge: false, scene: Scene::Specimens { bare }, water_level: 0, ..Self::default() }
    }

    /// Water surface height in cells.
    pub fn wl(&self) -> i32 {
        self.water_level * self.res
    }

    /// World size in cells.
    pub fn size(&self) -> IVec3 {
        self.chunks * CHUNK
    }
}

/// Worlds under 30 m deep (test scenes) keep the terrain of generator v3:
/// the fixed stream course and section, unwarped hills. Their water, dry
/// ground and falling pieces were laid out around it.
pub(crate) fn small_world(p: &GenParams) -> bool {
    p.chunks.z * CHUNK < 300 * p.res
}

/// Smooth 1D noise in -1..1 (Catmull-Rom through a value per integer).
fn noise1(seed: u32, x: f32) -> f32 {
    let i = x.floor() as i32;
    let t = x - i as f32;
    let v = |k: i32| (hash2(seed, i + k, 0x51DE) >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
    let (a, b, c, d) = (v(-1), v(0), v(1), v(2));
    let t2 = t * t;
    0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 + (3.0 * (b - c) + d - a) * t2 * t).clamp(-2.0, 2.0) * 0.8
}

/// Centre line of the stream (z in cells) as a function of x: drawn from
/// the seed, a wide meander and a smaller one on it, kept clear of the
/// world's edges. See `small_world` for the test scenes.
pub fn stream_center_z(p: &GenParams, x: f32) -> f32 {
    let r = p.res as f32;
    let (size_z, x) = ((p.chunks.z * CHUNK) as f32 / r, x / r);
    if small_world(p) {
        return (size_z * 0.5 + 55.0 * (x / 110.0).sin() + 20.0 * (x / 47.0 + 1.3).sin()) * r;
    }
    if p.scene.woodland() {
        let bend = 53.0 * ((x - 214.0) / 64.0).sin() + 29.0 * noise1(p.seed ^ 0x5c1, x / 72.0);
        return (size_z * 0.5 + bend + far_meander(p, x)) * r;
    }
    let z = size_z * 0.5 + 170.0 * noise1(p.seed ^ 0x5C0, x / 320.0) + 45.0 * noise1(p.seed ^ 0x5C1, x / 110.0);
    let margin = (size_z * 0.5 - 40.0).clamp(0.0, 170.0);
    (z.clamp(size_z * 0.5 - margin, size_z * 0.5 + margin) + far_meander(p, x)) * r
}

/// Centre of the first buildable terrace of the meadow scenes
/// ([`Scene::meadows`]), in cells.
/// The four 2 m floor tiles around this grid intersection sit level.
pub fn vale_landing(p: &GenParams) -> IVec3 {
    let x = 180 * p.res;
    let z = (stream_center_z(p, x as f32) / p.res as f32 - 76.) / 20.;
    IVec3::new(x, p.wl() + 9 * p.res, z.round() as i32 * 20 * p.res)
}

/// The middle of the valley the stream winds in: its course without the
/// small bends, 10 cm units at `x` in cells.
pub(crate) fn valley_center_z(p: &GenParams, x: f32) -> f32 {
    let r = p.res as f32;
    (p.chunks.z * CHUNK) as f32 / r * 0.5 + far_meander(p, x / r)
}

/// Beyond the world's ends (the distant land, see [`crate::far`]) the
/// stream swings wider. Exactly zero inside the world and for 5 m past its
/// ends, so the world's own terrain does not change.
fn far_meander(p: &GenParams, x: f32) -> f32 {
    let size_x = (p.chunks.x * CHUNK) as f32 / p.res as f32;
    let out = (-x).max(x - size_x);
    if out <= 50.0 {
        return 0.0;
    }
    let t = ((out - 50.0) / 1500.0).min(1.0);
    t * t * (3.0 - 2.0 * t) * 900.0 * noise1(p.seed ^ 0x5C5, x / 2200.0)
}

/// The stream's cross-section at `x` (10 cm units): bed half-width, and how
/// far the valley reaches on the −z and on the +z side. Both change slowly
/// along the stream and apart from each other: a shallow meadow bank on one
/// side, a steep one on the other.
fn stream_section(p: &GenParams, x: f32) -> (f32, f32, f32) {
    if small_world(p) {
        return (26.0, 70.0, 70.0);
    }
    let u = |salt: u32, scale: f32| noise1(p.seed ^ salt, x / scale) * 0.5 + 0.5;
    if p.scene.woodland() {
        // Spring pools taper into shallow runs. Vary spacing without
        // introducing discontinuities where adjacent reaches meet.
        let phase = (x - 247.0) / 69.0 + 0.35 * noise1(p.seed ^ 0xbee, x / 130.0);
        let width = 7.0 + 4.0 * u(0x5c2, 42.0) + (27.0 + 14.0 * u(0x5c3, 173.0)) * phase.cos().powi(6);
        return (width, width + 45.0, width + 54.0);
    }
    let width = 26.0 * (0.8 + 0.4 * u(0x5C2, 250.0));
    let bank = |salt: u32| 42.0 + 70.0 * u(salt, 280.0);
    (width, bank(0x5C3), bank(0x5C4))
}

/// The stream across one x (all it takes from x alone, so a chunk works it
/// out once per row of columns): centre (10 cm units), how much a z
/// distance shrinks across the stream, bed half-width and both banks.
#[derive(Clone, Copy)]
pub(crate) struct StreamAt {
    pub(crate) zc: f32,
    pub(crate) across: f32,
    width: f32,
    pub(crate) bank_lo: f32,
    pub(crate) bank_hi: f32,
}

fn stream_at(p: &GenParams, x: i32) -> StreamAt {
    stream_at_f(p, x as f32)
}

/// [`stream_at`] at any x in cells (the distant land samples between them).
pub(crate) fn stream_at_f(p: &GenParams, x: f32) -> StreamAt {
    let r = p.res as f32;
    let zc = stream_center_z(p, x) / r;
    // the distance taken across the stream (where it runs aslant, z alone
    // overstates it)
    let across = if small_world(p) {
        1.0
    } else {
        let slope = (stream_center_z(p, x + r) - stream_center_z(p, x - r)) / (2.0 * r);
        1.0 / (1.0 + slope * slope).sqrt()
    };
    let (width, bank_lo, bank_hi) = stream_section(p, x / r);
    StreamAt { zc, across, width, bank_lo, bank_hi }
}

/// Keep exposed scarps rocky and let grass grow on their upper shelves.
pub(crate) fn wildwood_rock(around: [f32; 4], cell: f32) -> bool {
    (around[0] - around[1]).abs().max((around[2] - around[3]).abs()) > 1.7 * cell
}

/// Heights on a globally aligned lattice, returned at every cell of a
/// square. Vale has metre-scale hills. Even at the finest voxel setting it
/// needs just one noise sample per decimetre, with continuous slopes across
/// chunks. Use identical weights for the generator, queries and far land.
pub(crate) fn height_grid(
    p: &GenParams,
    origin: IVec2,
    side: usize,
    stride: i32,
    cell: f32,
    centre: f32,
    height: impl Fn(f32, f32, &StreamAt) -> f32,
) -> Vec<f32> {
    let phase = origin.rem_euclid(IVec2::splat(stride));
    let lo = origin - phase;
    let step = stride as usize;
    let count = |offset: i32| (side - 1 + offset as usize).div_ceil(step) + 1;
    let (width, depth) = (count(phase.x), count(phase.y));
    let mut grid = vec![0.; width * depth];
    for i in 0..width {
        let x = ((lo.x + i as i32 * stride) as f32 + centre) * cell;
        let st = stream_at_f(p, x * p.res as f32);
        for j in 0..depth {
            let z = ((lo.y + j as i32 * stride) as f32 + centre) * cell;
            grid[i + j * width] = height(x, z, &st);
        }
    }
    if step == 1 {
        return grid;
    }
    let weights = |i: usize| (i / step, (i % step) as f32 / stride as f32);
    let mut out = Vec::with_capacity(side * side);
    for j in 0..side {
        let (a, v) = weights(j + phase.y as usize);
        let b = (a + 1).min(depth - 1);
        for i in 0..side {
            let (l, u) = weights(i + phase.x as usize);
            let r = (l + 1).min(width - 1);
            let span = |k| grid[l + k * width] + (grid[r + k * width] - grid[l + k * width]) * u;
            let first = span(a);
            out.push(first + (span(b) - first) * v);
        }
    }
    out
}

fn vale_grid(p: &GenParams, origin: IVec2, side: usize) -> Vec<f32> {
    height_grid(p, origin, side, p.res, 1. / p.res as f32, 0., |x, z, st| relief(p, x, z, st))
}

fn woodland_cell(p: &GenParams, grid: &[f32], side: usize, i: usize) -> (i32, MaterialId) {
    let r = p.res as f32;
    let h = (grid[i] * r).round() as i32;
    let top = if h < p.wl() {
        SAND
    } else if wildwood_rock([grid[i + 1], grid[i - 1], grid[i + side], grid[i - side]], 1. / r) {
        STONE
    } else {
        GRASS
    };
    (h.max(1), top)
}

/// Terrain height (number of solid cells in the column) and top material.
pub fn column(p: &GenParams, x: i32, z: i32) -> (i32, MaterialId) {
    if p.scene.meadows() && p.res > 1 {
        return woodland_cell(p, &vale_grid(p, IVec2::new(x - 1, z - 1), 3), 3, 4);
    }
    column_at(p, x, z, &stream_at(p, x))
}

fn column_at(p: &GenParams, x: i32, z: i32, st: &StreamAt) -> (i32, MaterialId) {
    if let Scene::Specimens { .. } = p.scene {
        return (10 * p.res, GRASS);
    }
    // shapes in 10 cm units, result in cells
    let r = p.res as f32;
    let h = relief(p, x as f32 / r, z as f32 / r, st);
    let hi = (h * r).round() as i32;
    if p.scene.woodland() {
        let fx = x as f32 / r;
        let fz = z as f32 / r;
        let step = 1.0 / r;
        let side = |dx: i32| relief(p, fx + dx as f32 * step, fz, &stream_at(p, x + dx));
        let top = if hi < p.wl() {
            SAND
        } else if wildwood_rock([side(1), side(-1), relief(p, fx, fz + step, st), relief(p, fx, fz - step, st)], step) {
            STONE
        } else {
            GRASS
        };
        return (hi.max(1), top);
    }
    let shore = (p.water_level + 2) * p.res;
    let top = if hi <= shore {
        SAND
    } else if (p.scene == Scene::Highlands && hi >= 175 * p.res) || (p.scene == Scene::Gorge && hi >= 132 * p.res) {
        STONE
    } else {
        GRASS
    };
    (hi.max(1), top)
}

/// The ground's height (10 cm units) at (`fx`, `fz`) (10 cm units), stream
/// valley included, before rounding to cells.
pub(crate) fn relief(p: &GenParams, fx: f32, fz: f32, st: &StreamAt) -> f32 {
    // the hills' noise is read at gently bent coordinates, so ridges do not
    // all run the same way (domain warping)
    let (wx, wz) = if small_world(p) {
        (0.0, 0.0)
    } else {
        ((fbm(p.seed ^ 0xD1, fx / 90.0, fz / 90.0, 2) - 0.5) * 70.0, (fbm(p.seed ^ 0xD2, fx / 90.0, fz / 90.0, 2) - 0.5) * 70.0)
    };
    if p.scene.meadows() {
        // Broad folds leave long, gently pitched meadows between the hills.
        // The stream cuts through them with a shallow, asymmetric floodplain.
        let ease = |v: f32| {
            let t = v.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let u = fx + wx * 0.52;
        let v = fz + wz * 0.52;
        let roll = fbm(p.seed, u / 354.0, v / 321.0, 2);
        let ridge = fbm(p.seed ^ 0x7391, (u + 0.31 * v) / 231.0, (v - 0.31 * u) / 382.0, 2);
        let grit = fbm(p.seed ^ 0xabcd, fx / 29.0, fz / 29.0, 2) - 0.5;
        let dz = fz - st.zc;
        let shore = dz.abs() * st.across - st.width + wx * 0.17 + grit * 4.0;
        let bend = if dz < 0.0 { wx } else { -wx };
        let inland = ease((shore - 9.0) / (116.0 + bend));
        let hill = 49.0 * ease((roll - 0.43) / 0.52) + 27.0 * ease((ridge - 0.48) / 0.45);
        let hollow = 18.0 * ease((0.28 - ridge) / 0.21);
        let land = 8.0 + inland * (hill - hollow) + grit * (1.4 + inland * 0.8);
        let bed = -5.0 - st.width * 0.28 + grit * 2.0;
        // Keep a wet channel through narrow bends, even where the two
        // bank gradients would otherwise meet just above the waterline.
        let channel = ease(dz.abs() * st.across / (st.width * 0.6));
        let ground = bed + (land - bed) * ease((shore + 16.0) / 36.0) * channel;
        // Fade a broad, dry terrace into the bank. Its centre is fixed
        // in world space so the stream's bends cannot tilt the floor.
        let base = p.water_level as f32;
        if (fx - 180.).abs() >= 70. {
            return base + ground;
        }
        let z = vale_landing(p).z as f32 / p.res as f32;
        let distance = ((fx - 180.).powi(2) + (fz - z).powi(2)).sqrt();
        let terrace = (1.0 - ease((distance - 29.0) / 41.0)) * ease((dz.abs() - 5.) / 14.);
        return base + ground + (9.0 - ground) * terrace;
    }
    let hills = fbm(p.seed, (fx + wx) / 160.0, (fz + wz) / 160.0, 5);
    let detail = fbm(p.seed ^ 0xABCD, fx / 23.0, fz / 23.0, 2);
    let mut h = 105.0 + hills * 90.0 + detail * 6.0;
    // Stream valley: smooth trench around the centre line
    let dz = fz - st.zc;
    let d = dz.abs() * st.across;
    let bed = (p.water_level - 18) as f32;
    let width = st.width;
    let bank = if dz < 0.0 { st.bank_lo } else { st.bank_hi };
    if p.scene.woodland() {
        let ease = |v: f32| {
            let t = v.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let level = p.water_level as f32;
        // Two intersecting systems of joints cut out buttresses and low
        // passes. The banks can run right up against a wall on either side.
        let u = fx + wx + 0.38 * fz;
        let v = fz + wz - 0.38 * fx;
        let joints = fbm(p.seed ^ 0x7391, u / 92.0, v / 128.0, 3);
        let grit = detail - 0.5;
        let shore = d - width + grit * 9.0 + wx * 0.21;
        let path = ease((shore - 13.0) / 22.0);
        let rock = joints + grit * 0.09 + (hills - 0.5) * 0.29;
        let face = ease((rock - 0.53) / 0.038) * 36.0 + ease((rock - 0.60) / 0.027) * 32.0 + ease((rock - 0.67) / 0.06) * 29.0;
        let spurs = face * ease((shore - 7.0 + wx * 0.8) / 12.0);
        // Off-channel hollows cut through the forest floor to the water table.
        let basin = fbm(p.seed ^ 0xa312, u / 110.0, v / 95.0, 2);
        let tarn = ease((0.285 - basin) / 0.14) * ease((shore - 37.0) / 27.0);
        let floor = level + 8.0 + grit * 5.0 + path * (6.0 + (hills - 0.5) * 23.0 + grit * 5.0);
        let dry = floor + spurs - tarn * 38.0;
        let bottom = level - 6.0 - 0.36 * width + grit * 4.0;
        let ground = bottom + (dry - bottom) * ease((shore + 11.0) / 23.0);
        // A dry landing with room to turn, even on a seed with steep banks.
        let landing = ((fx - 174.0).powi(2) + (dz + 49.0).powi(2)).sqrt();
        return level + 9.0 + (ground - level - 9.0) * ease((landing - 14.0) / 27.0);
    }
    if p.scene == Scene::Gorge {
        // Opposite banks alternate between sheltered beaches and buttresses.
        // Keep the stream bed open even at the narrowest bends.
        let bay = (0.5 + (hills - 0.5) * 1.5 + 0.24 * (fx / 55.0 + dz.signum() * 1.6).sin()).clamp(0.0, 1.0);
        let edge = width * (0.84 + 0.5 * bay) + (detail - 0.5) * 9.0;
        let beach = ((d - edge + 10.0) / 26.0).clamp(0.0, 1.0);
        let ledge = ((d - edge - 19.0 - 42.0 * bay + (detail - 0.5) * 18.0) / 18.0).clamp(0.0, 1.0);
        let shelf = bed + 7.0 * detail + beach * beach * (3.0 - 2.0 * beach) * 27.0;
        return shelf + (h - shelf) * ledge * ledge * (3.0 - 2.0 * ledge);
    }
    if p.scene == Scene::Highlands {
        // Shallow steps break into steep, exposed rock near the summit.
        // Bend both the ridge and the tarn shore with the same warp as the hills.
        let ridge = 1.0 - (2.0 * hills - 1.0).abs();
        let bench = (ridge * 5.0).clamp(0.0, 5.0);
        let lip = ((bench.fract() - 0.28) * 2.3).clamp(0.0, 1.0);
        h = 110.0 + (bench.floor() + lip * lip * (3.0 - 2.0 * lip)) * 15.0 + detail * 8.0;
        // Connected depressions, with a different axis to the river.
        // Their shores meander independently of the chunk grid.
        let basins = fbm(p.seed ^ 0xb451, (fx + wx + 0.36 * fz) / 210.0, (fz + wz - 0.36 * fx) / 150.0, 3);
        let t = ((basins + (detail - 0.5) * 0.07 - 0.26) / 0.25).clamp(0.0, 1.0);
        let bottom = bed + detail * 9.0;
        h = bottom + (h - bottom) * t * t * (3.0 - 2.0 * t);
    }
    if d < bank {
        let t = ((d - width) / (bank - width)).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        let valley = bed + (d / width).min(1.0) * 6.0;
        h = valley + (h - valley) * s;
    }
    h
}

#[cfg(test)]
fn cell_material(p: &GenParams, y: i32, h: i32, top: MaterialId, x: i32, z: i32) -> MaterialId {
    if y < h {
        let dirt_depth = (4 + (hash2(p.seed, x / p.res, z / p.res) % 3) as i32) * p.res;
        if y >= h - p.res || (p.scene.woodland() && top == STONE) {
            // the top layer is 10 cm thick at every resolution
            top
        } else if y >= h - dirt_depth {
            if top == SAND {
                SAND
            } else {
                DIRT
            }
        } else if gravel(p, x, y, z) {
            GRAVEL
        } else {
            STONE
        }
    } else if y < p.wl() && h <= p.wl() {
        WATER
    } else {
        AIR
    }
}

struct Heights {
    surface: [[(i32, MaterialId); CHUNK as usize]; CHUNK as usize],
    soil_floor: [[i32; CHUNK as usize]; CHUNK as usize],
    brick_range: [[(i32, i32); 4]; 4],
    top: i32,
}

/// Terrain heights of one 32×32 chunk column (shared by every chunk above it).
fn column_heights(p: &GenParams, cx: i32, cz: i32) -> Box<Heights> {
    let mut heights = Box::new(Heights {
        soil_floor: [[0; CHUNK as usize]; CHUNK as usize],
        surface: [[(0, AIR); CHUNK as usize]; CHUNK as usize],
        brick_range: [[(i32::MAX, i32::MIN); 4]; 4],
        top: i32::MIN,
    });
    // One shared halo for slope samples across chunk boundaries.
    let wild = p.scene.woodland();
    let side = (CHUNK + 2) as usize;
    let streams: Vec<StreamAt> = if wild { vec![] } else { (0..CHUNK).map(|lx| stream_at(p, cx * CHUNK + lx)).collect() };
    let origin = IVec2::new(cx, cz) * CHUNK - IVec2::ONE;
    let grid = if p.scene.meadows() {
        vale_grid(p, origin, side)
    } else if wild {
        height_grid(p, origin, side, 1, 1. / p.res as f32, 0., |x, z, st| relief(p, x, z, st))
    } else {
        vec![]
    };
    for lz in 0..CHUNK {
        for lx in 0..CHUNK {
            let cell = if wild {
                let i = (lz + 1) as usize * side + (lx + 1) as usize;
                woodland_cell(p, &grid, side, i)
            } else {
                column_at(p, cx * CHUNK + lx, cz * CHUNK + lz, &streams[lx as usize])
            };
            heights.surface[lz as usize][lx as usize] = cell;
            // A soil column shares one depth across every brick it
            // crosses. At 1.25 cm this replaces up to 64 hashes.
            let (x, z) = ((cx * CHUNK + lx) / p.res, (cz * CHUNK + lz) / p.res);
            heights.soil_floor[lz as usize][lx as usize] = cell.0 - (4 + (hash2(p.seed, x, z) % 3) as i32) * p.res;
            let range = &mut heights.brick_range[(lz / BRICK) as usize][(lx / BRICK) as usize];
            range.0 = range.0.min(cell.0);
            range.1 = range.1.max(cell.0);
            heights.top = heights.top.max(cell.0);
        }
    }
    heights
}

pub fn generate_chunk(p: &GenParams, c: IVec3) -> Chunk {
    chunk_from_heights(p, c, &column_heights(p, c.x, c.z))
}

fn chunk_from_heights(p: &GenParams, c: IVec3, heights: &Heights) -> Chunk {
    let mut chunk = Chunk::default();
    let base = c * CHUNK;
    if base.y >= heights.top.max(p.wl()) {
        return chunk; // all air
    }
    if let Some(caves) = crate::caves::Caves::new(p).filter(|_| p.scene.has_caves()) {
        chunk = plain_chunk(p, base, heights);
        caves.carve(c, |lx, lz| heights.surface[lz as usize][lx as usize].0, &mut chunk);
        return chunk;
    }
    plain_chunk(p, base, heights)
}

fn plain_chunk(p: &GenParams, base: IVec3, heights: &Heights) -> Chunk {
    let mut chunk = Chunk::default();
    for bz in 0..4 {
        for by in 0..4 {
            for bx in 0..4 {
                let y0 = base.y + by * BRICK;
                let (hmin, hmax) = heights.brick_range[bz as usize][bx as usize];
                let slot = (bx + by * 4 + bz * 16) as usize;
                if y0 + BRICK <= hmin - 8 * p.res {
                    *chunk.brick_mut(slot) = deep_brick(p, base + IVec3::new(bx, by, bz) * BRICK);
                    continue;
                }
                if y0 >= hmax.max(p.wl()) {
                    continue; // empty
                }
                if y0 >= hmax && y0 + BRICK <= p.wl() {
                    *chunk.brick_mut(slot) = Brick::Uniform(WATER);
                    continue;
                }
                let o = base + IVec3::new(bx, by, bz) * BRICK;
                *chunk.brick_mut(slot) = surface_brick(p, heights, o, bx, bz);
            }
        }
    }
    chunk
}

fn surface_brick(p: &GenParams, heights: &Heights, o: IVec3, bx: i32, bz: i32) -> Brick {
    // At the finest resolution a gravel band is exactly one brick
    // high. All 512 cells share the same gravel decision.
    let deep = if p.res == BRICK && gravel(p, o.x, o.y, o.z) { GRAVEL } else { STONE };
    let mut d = [AIR; CELLS_PER_BRICK];
    for lz in 0..BRICK {
        let z = (bz * BRICK + lz) as usize;
        for lx in 0..BRICK {
            let x = (bx * BRICK + lx) as usize;
            let (h, top) = heights.surface[z][x];
            let sub = if top == SAND { SAND } else { DIRT };
            let skin = if p.scene.woodland() && top == STONE { i32::MIN } else { h - p.res };
            let floor = heights.soil_floor[z][x];
            for ly in 0..BRICK {
                let y = o.y + ly;
                let m = if y >= h {
                    if y < p.wl() {
                        WATER
                    } else {
                        AIR
                    }
                } else if y >= skin {
                    top
                } else if y >= floor {
                    sub
                } else if p.res == BRICK {
                    deep
                } else if gravel(p, o.x + lx, y, o.z + lz) {
                    GRAVEL
                } else {
                    STONE
                };
                d[(lx + ly * BRICK + lz * BRICK * BRICK) as usize] = m;
            }
        }
    }
    if d.iter().all(|&m| m == d[0]) {
        return if d[0] == AIR { Brick::Empty } else { Brick::Uniform(d[0]) };
    }
    let mut b = Brick::Mixed(Box::new(d));
    b.compact();
    b
}

/// Deep bricks are uniform stone unless a gravel vein crosses them.
/// Sparse gravel pockets (in 10 cm units, so they keep their size at any resolution).
fn gravel(p: &GenParams, x: i32, y: i32, z: i32) -> bool {
    let r = p.res;
    gravel_block(p.seed, x.div_euclid(3 * r), y.div_euclid(r), z.div_euclid(3 * r))
}

fn gravel_block(seed: u32, x: i32, y: i32, z: i32) -> bool {
    hash2(seed ^ 0x51, x + y * 7, z).is_multiple_of(97)
}

fn deep_brick(p: &GenParams, o: IVec3) -> Brick {
    // Gravel is constant over 3 × 1 × 3 decimetres. Fill the intersecting
    // runs directly so a single vein doesn't require 512 material queries.
    let r = p.res;
    if r == BRICK {
        return Brick::Uniform(if gravel_block(p.seed, o.x.div_euclid(3 * r), o.y.div_euclid(r), o.z.div_euclid(3 * r)) { GRAVEL } else { STONE });
    }
    let mut cells = None;
    let block = IVec3::new(3 * r, r, 3 * r);
    let span = |a: i32, d: i32| a.div_euclid(d)..=(a + BRICK - 1).div_euclid(d);
    for kz in span(o.z, 3 * r) {
        for ky in span(o.y, r) {
            for kx in span(o.x, 3 * r) {
                if gravel_block(p.seed, kx, ky, kz) {
                    let start = IVec3::new(kx, ky, kz) * block - o;
                    let lo = start.max(IVec3::ZERO);
                    let hi = (start + block).min(IVec3::splat(BRICK));
                    let d = cells.get_or_insert_with(|| Box::new([STONE; CELLS_PER_BRICK]));
                    for z in lo.z..hi.z {
                        for y in lo.y..hi.y {
                            let row = BRICK * (y + BRICK * z);
                            d[(row + lo.x) as usize..(row + hi.x) as usize].fill(GRAVEL);
                        }
                    }
                }
            }
        }
    }
    let Some(d) = cells else { return Brick::Uniform(STONE) };
    let mut b = Brick::Mixed(d);
    b.compact();
    b
}

/// The chunks `keep` picks of one column, with trees, compacted (`None` for
/// the others).
fn column_chunks(p: &GenParams, flora: Option<&Flora>, cx: i32, cz: i32, keep: impl Fn(i32) -> bool) -> Vec<Option<Chunk>> {
    let h = column_heights(p, cx, cz);
    let mut chunks: Vec<Option<Chunk>> = (0..p.chunks.y).map(|cy| keep(cy).then(|| chunk_from_heights(p, IVec3::new(cx, cy, cz), &h))).collect();
    if let Some(f) = flora {
        f.draw(p, cx, cz, &mut chunks);
    }
    for ch in chunks.iter_mut().flatten() {
        ch.compact();
    }
    chunks
}

/// Kinds of work done in the background while the game runs, most urgent
/// first. They share [`background_cores`]: a piece of work waits while
/// more urgent work waits. The land the simulation loads next comes first
/// (a column it needs that is not made yet is made on the simulation's own
/// thread, in the middle of a tick), then the land drawn in fine cells
/// round the eye (which shares those columns), then the distant levels,
/// which always keep one core so they are never starved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Background {
    /// The land the simulation loads next ([`crate::stream`]).
    Ahead = 0,
    /// The far land drawn in fine cells round the eye.
    Near = 1,
    /// The coarse levels of the distant land.
    Coarse = 2,
}

thread_local! {
    static BACKGROUND: std::cell::Cell<Option<Background>> = const { std::cell::Cell::new(None) };
}

/// Run `f` as background work of kind `kind`: the parallel maps it starts
/// take their share of the cores by priority (see [`Background`]), and
/// the calling thread gives way to the frame's meanwhile. Not the land
/// the simulation loads next, which a tick waits for: below normal it
/// held back 113 to 320 ticks in 600 frames of fast flight instead of 51
/// to 128.
pub fn as_background<R>(kind: Background, f: impl FnOnce() -> R) -> R {
    let before = BACKGROUND.replace(Some(kind));
    let priority = if kind == Background::Ahead { None } else { yield_to_frame() };
    let r = f();
    restore_priority(priority);
    BACKGROUND.set(before);
    r
}

#[derive(Default)]
struct Cores {
    busy: usize,
    /// Waiting and running pieces of work of each kind.
    waiting: [usize; 3],
    running: [usize; 3],
}

static CORES: std::sync::Mutex<Cores> = std::sync::Mutex::new(Cores { busy: 0, waiting: [0; 3], running: [0; 3] });
/// Per kind: woken one at a time, the most urgent waiting kind first (a
/// crowd of waiters woken at every freed core would take the frame's core).
static CORES_FREED: [std::sync::Condvar; 3] = [const { std::sync::Condvar::new() }; 3];

/// Cores background work may use at once: half of them. The other half
/// keeps the frame, the simulation (whose own parallel work takes every
/// core for a moment) and the graphics driver's threads from waiting for a
/// time slice: with all but two given away, fast flight over new land had
/// a tick median of 7 ms and 15 dropped ticks in 20 s, with half 2 ms and 1.
pub fn background_cores() -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COUNT.get_or_init(|| (std::thread::available_parallelism().map_or(1, usize::from) / 2).max(1))
}

/// Let the calling thread, one that does only background work, give way
/// to the frame's: at the same priority the frame's thread waited for the
/// cores in fast flight over new land, between two frames with nothing to
/// do, up to half a second (2.4 to 3.5 s in 40 waits over 5 ms in 1,500
/// frames; with this 0.3 to 0.5 s, none over 80 ms). Returns the priority
/// it had, for [`restore_priority`].
fn yield_to_frame() -> Option<i32> {
    #[cfg(windows)]
    {
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
        // SAFETY: the pseudo handle of the calling thread is always valid,
        // and a failure leaves the priority as it was.
        unsafe {
            let was = thread_priority::GetThreadPriority(thread_priority::GetCurrentThread());
            if was > THREAD_PRIORITY_BELOW_NORMAL && was != thread_priority::THREAD_PRIORITY_ERROR_RETURN {
                thread_priority::SetThreadPriority(thread_priority::GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                return Some(was);
            }
        }
    }
    None
}

/// Make the calling thread the one that draws the frames and steps the
/// simulation: above normal priority on Windows (elsewhere nothing), so
/// that the land made on the other cores never makes it wait for a core.
/// At normal priority, in flight at 30 m/s over new land, it waited 1.4
/// to 1.6 s in all over 1,500 frames, up to 275 ms at once, and the
/// simulation kept 60 ticks a second; above normal it does not wait, and
/// keeps 77. The thread mostly sleeps waiting for the display, so the
/// other cores lose little.
pub fn frame_thread() {
    #[cfg(windows)]
    {
        const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
        // SAFETY: as in `yield_to_frame`
        unsafe {
            thread_priority::SetThreadPriority(thread_priority::GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// The threads that share out the parallel parts of a tick (the water's
/// look ahead, its display, the currents of its columns). They run only
/// while a tick waits for them, so they get the priority of the frame's
/// thread: at normal priority the land made for the walk ahead took their
/// cores, and a wave in a lake took twice as long a step in the game as
/// it did alone.
pub(crate) fn tick_workers() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new().thread_name(|i| format!("tick worker {i}")).start_handler(|_| frame_thread()).build().expect("tick worker threads")
    })
}

/// Give the calling thread back the priority [`yield_to_frame`] took.
fn restore_priority(was: Option<i32>) {
    #[cfg(windows)]
    if let Some(p) = was {
        // SAFETY: as in `yield_to_frame`
        unsafe {
            thread_priority::SetThreadPriority(thread_priority::GetCurrentThread(), p);
        }
    }
    #[cfg(not(windows))]
    let _ = was;
}

#[cfg(windows)]
mod thread_priority {
    pub const THREAD_PRIORITY_ERROR_RETURN: i32 = 0x7fff_ffff;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetCurrentThread() -> *mut std::ffi::c_void;
        pub fn GetThreadPriority(thread: *mut std::ffi::c_void) -> i32;
        pub fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    }
}

/// One core for one piece of background work, until dropped.
struct Permit(usize);

impl Permit {
    fn take(kind: Background) -> Self {
        let k = kind as usize;
        let cores = background_cores();
        let mut c = CORES.lock().unwrap();
        c.waiting[k] += 1;
        loop {
            let urgent_waits = c.waiting[..k].iter().any(|&n| n > 0);
            // the coarse levels keep one core whatever else waits
            let kept = kind == Background::Coarse && c.running[k] == 0;
            if c.busy < cores && (!urgent_waits || kept) {
                break;
            }
            c = CORES_FREED[k].wait(c).unwrap();
        }
        c.waiting[k] -= 1;
        c.running[k] += 1;
        c.busy += 1;
        // a core may still be free for the next waiter
        wake_next(&c);
        Permit(k)
    }
}

/// Wake the waiter that may take a free core: the most urgent kind
/// waiting, or the coarse levels when they hold none.
fn wake_next(c: &Cores) {
    if c.busy >= background_cores() {
        return;
    }
    let coarse = Background::Coarse as usize;
    if c.waiting[coarse] > 0 && c.running[coarse] == 0 {
        CORES_FREED[coarse].notify_one();
    } else if let Some(k) = (0..3).find(|&k| c.waiting[k] > 0) {
        CORES_FREED[k].notify_one();
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut c = CORES.lock().unwrap();
        c.busy -= 1;
        c.running[self.0] -= 1;
        wake_next(&c);
    }
}

/// Run `f` over `items` on all cores; results in item order.
pub(crate) fn par_map<T: Sync, U: Send>(items: &[T], f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    par_map_with_workers(items, std::thread::available_parallelism().map_or(1, usize::from), f)
}

pub(crate) fn par_map_with_workers<T: Sync, U: Send>(items: &[T], workers: usize, f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let threads = workers.clamp(1, items.len().max(1));
    // background work shares the cores by priority (see `Background`)
    let prio = BACKGROUND.get();
    let f = &|x: &T| match prio {
        Some(p) => {
            let _permit = Permit::take(p);
            f(x)
        }
        None => f(x),
    };
    // Open water and dense crowns have very different costs. Claim the
    // next column on completion and restore input order before insertion.
    let next = &std::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<(usize, U)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(move || {
                    if prio.is_some_and(|p| p != Background::Ahead) {
                        yield_to_frame(); // a thread of its own, gone after
                    }
                    let mut out = Vec::with_capacity(items.len().div_ceil(threads));
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(x) = items.get(i) else { break };
                        out.push((i, f(x)));
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("generator thread")).collect()
    });
    parts.sort_unstable_by_key(|(i, _)| *i);
    parts.into_iter().map(|(_, u)| u).collect()
}

/// Generate the whole bounded world, then decorate (trees, bridge).
pub fn generate_world(p: &GenParams) -> World {
    if p.scene == Scene::Stored {
        return World::new();
    }
    if p.scene == Scene::Acceptance {
        return acceptance_world(p);
    }
    if p.scene == Scene::Forest {
        return forest_world(p);
    }
    if let Scene::Custom { .. } = p.scene {
        let mut w = World::new();
        w.mark_all_dirty();
        let coords: Vec<IVec3> = (0..p.chunks.z).flat_map(|z| (0..p.chunks.y).flat_map(move |y| (0..p.chunks.x).map(move |x| IVec3::new(x, y, z)))).collect();
        for (c, ch) in generate_chunks(p, &coords).unwrap_or_default() {
            w.insert_chunk(c, ch);
        }
        return w;
    }
    let mut w = World::new();
    w.mark_all_dirty();
    // chunk columns are independent pure functions of (seed, version, coords):
    // generate them on all cores, insert in a fixed order
    let cols: Vec<(i32, i32)> = (0..p.chunks.z).flat_map(|cz| (0..p.chunks.x).map(move |cx| (cx, cz))).collect();
    // plants are fixed by the seed; each column draws the parts that reach
    // it, in the same global order, so the result does not depend on the threads
    let flora = p.trees.then(|| match p.scene {
        Scene::Specimens { bare } => crate::flora::specimens(p, bare).0,
        _ => landscape_flora(p),
    });
    let parts = par_map(&cols, |&(cx, cz)| column_chunks(p, flora.as_ref(), cx, cz, |_| true));
    for (&(cx, cz), chunks) in cols.iter().zip(parts) {
        for (cy, ch) in chunks.into_iter().enumerate() {
            w.insert_chunk(IVec3::new(cx, cy as i32, cz), ch.expect("whole column"));
        }
    }
    if p.bridge {
        place_bridge(p, &mut w);
    }
    w
}

/// Base terrain for some chunks, exactly as [`generate_world`] makes them
/// (checkpoint load: only the chunks it cannot take elsewhere). The chunk
/// columns under the bridge are generated together in a small world and the
/// bridge built there (its posts read the terrain around them). None for the
/// acceptance scene.
pub fn generate_chunks(p: &GenParams, coords: &[IVec3]) -> Option<Vec<(IVec3, Chunk)>> {
    if let Scene::Custom { .. } = p.scene {
        // chunks are independent: made on all cores, returned in the order asked
        let g = generator(p.scene)?;
        if coords.is_empty() {
            return Some(Vec::new());
        }
        let bins = decoration_bins(p, g.as_ref());
        let chunks = par_map(coords, |&c| {
            let mut chunk = g.chunk(p, c);
            if let Some(shapes) = bins.get(&c) {
                decorate(&mut chunk, c * CHUNK, shapes);
            }
            chunk
        });
        return Some(coords.iter().copied().zip(chunks).collect());
    }
    if !matches!(p.scene, Scene::Landscape | Scene::Highlands | Scene::Gorge | Scene::Wildwood | Scene::Vale | Scene::Alpine) {
        return None;
    }
    let flora = p.trees.then(|| landscape_flora(p));
    let want: crate::fasthash::FastSet<IVec3> = coords.iter().copied().collect();
    let mut out = vec![];
    // the bridge's columns, up to the highest chunk it writes (its headroom);
    // the chunks above it are plain terrain
    let bridge = p.bridge.then(|| {
        let r = p.res;
        let x0 = (p.chunks.x * CHUNK) / 2 - 6 * r;
        let x1 = x0 + 12 * r;
        let zc = stream_center_z(p, (x0 + x1) as f32 * 0.5).round() as i32;
        let half_span = 62 * r;
        let top = ((p.water_level + 14) * r + 20 * r) / CHUNK;
        let (lo, hi) = (IVec3::new(x0 - 1, 0, zc - half_span - 1), IVec3::new(x1, 0, zc + half_span + 1));
        let (c0, c1) = (lo.div_euclid(IVec3::splat(CHUNK)).max(IVec3::ZERO), hi.div_euclid(IVec3::splat(CHUNK)).min(p.chunks - IVec3::ONE));
        (c0, c1, top)
    });
    let in_bridge = |c: IVec3| bridge.is_some_and(|(c0, c1, top)| c.x >= c0.x && c.x <= c1.x && c.z >= c0.z && c.z <= c1.z && c.y <= top);
    if let Some((c0, c1, top)) = bridge.filter(|_| coords.iter().any(|&c| in_bridge(c))) {
        let cols: Vec<(i32, i32)> = (c0.z..=c1.z).flat_map(|cz| (c0.x..=c1.x).map(move |cx| (cx, cz))).collect();
        let parts = par_map(&cols, |&(cx, cz)| column_chunks(p, flora.as_ref(), cx, cz, |cy| cy <= top));
        let mut w = World::new();
        w.mark_all_dirty();
        for (&(cx, cz), chunks) in cols.iter().zip(parts) {
            for (cy, ch) in chunks.into_iter().enumerate() {
                if let Some(ch) = ch {
                    w.insert_chunk(IVec3::new(cx, cy as i32, cz), ch);
                }
            }
        }
        place_bridge(p, &mut w);
        for &c in coords.iter().filter(|&&c| in_bridge(c)) {
            out.push((c, w.chunks.remove(&c)?));
        }
    }
    // Other columns were already compacted by column_chunks.
    let mut cols: Vec<(i32, i32)> = coords.iter().filter(|&&c| !in_bridge(c)).map(|c| (c.x, c.z)).collect();
    cols.sort_unstable_by_key(|&(x, z)| (z, x));
    cols.dedup();
    let parts = par_map(&cols, |&(cx, cz)| {
        column_chunks(p, flora.as_ref(), cx, cz, |cy| {
            let c = IVec3::new(cx, cy, cz);
            want.contains(&c) && !in_bridge(c)
        })
    });
    for (&(cx, cz), chunks) in cols.iter().zip(parts) {
        for (cy, ch) in chunks.into_iter().enumerate() {
            if let Some(ch) = ch {
                out.push((IVec3::new(cx, cy as i32, cz), ch));
            }
        }
    }
    Some(out)
}

/// The forest model, embedded so the scene is the same everywhere.
pub const FOREST_VOX: &[u8] = include_bytes!("../assets/material_forest.vox");

/// Material of each palette index of the forest model (index 0 = empty).
pub const FOREST_PALETTE: [MaterialId; 14] = {
    use crate::material::ids::*;
    [AIR, STONE, DIRT, GRASS, LOG, LEAVES, LEAVES_PINK, LEAVES_COPPER, FLOWER_YELLOW, FLOWER_PURPLE, FLOWER_CYAN, FLOWER_PINK, FLOWER_CENTRE, PATH]
};

/// The forest model in engine axes: dims (5 cm cells) and dense materials.
pub fn forest_model() -> &'static ([usize; 3], Vec<MaterialId>) {
    static M: std::sync::OnceLock<([usize; 3], Vec<MaterialId>)> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let m = crate::vox::VoxModel::parse(FOREST_VOX).expect("embedded forest model");
        let mats = m.dense().into_iter().map(|i| FOREST_PALETTE.get(i as usize).copied().unwrap_or(crate::material::ids::STONE)).collect();
        (m.engine_dims(), mats)
    })
}

/// The forest scene: each 5 cm model cell becomes (res/2)³ cells; at 10 cm
/// a cell takes the most common material of its 2³ model cells, if at least
/// half of them are filled.
fn forest_world(p: &GenParams) -> World {
    let ([dx, dy, dz], src) = forest_model();
    let (dx, dy, dz) = (*dx as i32, *dy as i32, *dz as i32);
    let r = p.res;
    let at = |s: IVec3| -> MaterialId {
        if s.x < 0 || s.y < 0 || s.z < 0 || s.x >= dx || s.y >= dy || s.z >= dz {
            return AIR;
        }
        src[(s.x + s.y * dx + s.z * dx * dy) as usize]
    };
    let mat = |q: IVec3| -> MaterialId {
        if r >= 2 {
            return at(q * 2 / r);
        }
        let mut n = [0u8; 256];
        for k in 0..8 {
            n[at(q * 2 + IVec3::new(k & 1, (k >> 1) & 1, k >> 2)) as usize] += 1;
        }
        if n[AIR as usize] > 4 {
            return AIR;
        }
        (1..256).max_by_key(|&m| (n[m], std::cmp::Reverse(m))).unwrap() as MaterialId
    };
    let coords: Vec<IVec3> = (0..p.chunks.z).flat_map(|cz| (0..p.chunks.y).flat_map(move |cy| (0..p.chunks.x).map(move |cx| IVec3::new(cx, cy, cz)))).collect();
    let chunks = par_map(&coords, |&c| {
        let mut ch = Chunk::default();
        for z in 0..CHUNK {
            for y in 0..CHUNK {
                for x in 0..CHUNK {
                    let m = mat(c * CHUNK + IVec3::new(x, y, z));
                    if m != AIR {
                        ch.set(IVec3::new(x, y, z), m);
                    }
                }
            }
        }
        ch.compact();
        ch
    });
    let mut w = World::new();
    w.mark_all_dirty();
    for (c, ch) in coords.into_iter().zip(chunks) {
        w.insert_chunk(c, ch);
    }
    w
}

/// The acceptance scene (see [`AcceptanceLayout`]).
fn acceptance_world(p: &GenParams) -> World {
    let l = AcceptanceLayout::at_res(p.res);
    let inside = |q: IVec3, (lo, hi): (IVec3, IVec3)| q.cmpge(lo).all() && q.cmplt(hi).all();
    let r = p.res;
    let mat = |q: IVec3| -> MaterialId {
        if inside(q, l.deck) {
            return PLANKS;
        }
        if inside(q, l.post) {
            return LOG;
        }
        if inside(q, l.reservoir) {
            return if q.y < l.reservoir_level { WATER } else { AIR };
        }
        if inside(q, l.channel) || inside(q, l.basin) || q.y >= l.ground {
            return AIR;
        }
        if q.y >= l.ground - r {
            GRASS
        } else if q.y >= l.ground - 4 * r {
            DIRT
        } else {
            STONE
        }
    };
    let mut w = World::new();
    w.mark_all_dirty();
    for cz in 0..p.chunks.z {
        for cy in 0..p.chunks.y {
            for cx in 0..p.chunks.x {
                let c = IVec3::new(cx, cy, cz);
                let mut ch = Chunk::default();
                for z in 0..CHUNK {
                    for y in 0..CHUNK {
                        for x in 0..CHUNK {
                            let m = mat(c * CHUNK + IVec3::new(x, y, z));
                            if m != AIR {
                                ch.set(IVec3::new(x, y, z), m);
                            }
                        }
                    }
                }
                ch.compact();
                w.insert_chunk(c, ch);
            }
        }
    }
    w
}

fn in_bounds(p: &GenParams, q: IVec3) -> bool {
    let max = p.chunks * CHUNK;
    q.x >= 0 && q.y >= 0 && q.z >= 0 && q.x < max.x && q.y < max.y && q.z < max.z
}

/// The bridge's footprint (cells): x0..x1 × z0..z1.
fn bridge_box(p: &GenParams) -> (i32, i32, i32, i32) {
    let r = p.res;
    let x0 = (p.chunks.x * CHUNK) / 2 - 6 * r;
    let x1 = x0 + 12 * r;
    let zc = stream_center_z(p, (x0 + x1) as f32 * 0.5).round() as i32;
    let half_span = 62 * r;
    (x0, x1, zc - half_span, zc + half_span + 1)
}

/// The landscape's plants, stones and creatures (kept clear of the bridge).
pub fn landscape_flora(p: &GenParams) -> Flora {
    crate::flora::build(p, p.bridge.then(|| bridge_box(p)))
}

/// A wooden footbridge across the stream with posts down to the bed —
/// the structure the "cut the last support" scenario will act on.
fn place_bridge(p: &GenParams, w: &mut World) {
    // all sizes in 10 cm units × r
    let r = p.res;
    let x0 = (p.chunks.x * CHUNK) / 2 - 6 * r;
    let x1 = x0 + 12 * r;
    let zc = stream_center_z(p, (x0 + x1) as f32 * 0.5).round() as i32;
    let deck_y = (p.water_level + 14) * r;
    let half_span = 62 * r;
    let rails = |x: i32| x < x0 + r || x >= x1 - r;
    for z in zc - half_span..=zc + half_span {
        for x in x0..x1 {
            // stop where the bank rises above the deck instead of tunnelling into it
            if column(p, x, z).0 > deck_y + r {
                continue;
            }
            for t in 0..r {
                let q = IVec3::new(x, deck_y + t, z);
                if in_bounds(p, q) {
                    w.set_raw(q, PLANKS);
                }
            }
            // clear headroom above the deck so it is walkable
            for y in r..20 * r {
                let a = IVec3::new(x, deck_y + y, z);
                if in_bounds(p, a) && !crate::material::is_foliage(w.material(a)) {
                    w.set_raw(a, AIR);
                }
            }
        }
        if column(p, x0, z).0 > deck_y + r || column(p, x1 - 1, z).0 > deck_y + r {
            continue;
        }
        for x in (x0..x1).filter(|&x| rails(x)) {
            // posts every 0.8 m, hand rail on top
            let lo = if (z - zc).rem_euclid(8 * r) < r { r } else { 8 * r };
            for y in lo..9 * r {
                w.set_raw(IVec3::new(x, deck_y + y, z), LOG);
            }
        }
    }
    // support posts at both ends and two in the stream
    for &pz in &[zc - half_span + 4 * r, zc - 20 * r, zc + 20 * r, zc + half_span - 4 * r] {
        for &px in &[x0 + r, x1 - 3 * r] {
            let mut y = deck_y - 1;
            while y > 0 {
                let mut hit = false;
                for dz in 0..2 * r {
                    for dx in 0..2 * r {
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
    // Only the posts, deck and headroom can have changed since column compaction.
    let chunk_size = IVec3::splat(CHUNK);
    let lo = IVec3::new(x0, deck_y.min(0), zc - half_span).div_euclid(chunk_size);
    let hi = IVec3::new(x1 - 1, deck_y + 20 * r - 1, zc + half_span).div_euclid(chunk_size);
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                if let Some(chunk) = w.chunks.get_mut(&IVec3::new(x, y, z)) {
                    chunk.compact();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {

    /// The forest model arrives whole: at 5 cm every model cell is one
    /// engine cell, so the material counts are the model's palette counts.
    #[test]
    fn forest_scene_matches_the_model() {
        let w = generate_world(&GenParams::forest(2));
        let counts = w.material_counts();
        use crate::material::ids::*;
        for (m, n) in [
            (STONE, 478_258),
            (DIRT, 264_555),
            (GRASS, 23_674),
            (LOG, 10_260),
            (LEAVES, 46_967),
            (LEAVES_PINK, 87_480),
            (LEAVES_COPPER, 69_776),
            (FLOWER_YELLOW, 411),
            (FLOWER_CENTRE, 403),
            (PATH, 1_531),
        ] {
            assert_eq!(counts.get(&m).copied().unwrap_or(0), n, "material {m}");
        }
        assert!(!counts.contains_key(&WATER));
    }
    use super::*;

    #[test]
    fn surface_layers_match_the_cell_definition() {
        for res in [1, 2, 4, 8] {
            for scene in [Scene::Landscape, Scene::Wildwood, Scene::Vale] {
                let p = GenParams { res, scene, ..Default::default() };
                for (cx, cz) in [(-1, -7), (6, 10), (14, 0), (18, 19)] {
                    let h = column_heights(&p, cx * res, cz * res);
                    for (bx, bz) in [(0, 3), (2, 1)] {
                        let y = h.surface[bz * 8][bx * 8].0;
                        for by in y.div_euclid(BRICK) - res..=y.div_euclid(BRICK) + 1 {
                            let (bx, bz) = (bx as i32, bz as i32);
                            let o = IVec3::new(cx * res * CHUNK + bx * BRICK, by * BRICK, cz * res * CHUNK + bz * BRICK);
                            let b = surface_brick(&p, &h, o, bx, bz);
                            for i in 0..CELLS_PER_BRICK {
                                let k = i as i32;
                                let d = IVec3::new(k % 8, k / 8 % 8, k / 64);
                                let (height, top) = h.surface[(bz * 8 + d.z) as usize][(bx * 8 + d.x) as usize];
                                let c = o + d;
                                assert_eq!(b.get(i), cell_material(&p, c.y, height, top, c.x, c.z));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn deep_bricks_match_gravel_at_every_resolution() {
        for res in [1, 2, 4, 8] {
            let p = GenParams { res, ..Default::default() };
            let kx = (-4096..0).find(|&x| gravel_block(p.seed, x, -3, 2)).unwrap();
            let vein = IVec3::new(kx * 3, -3, 6) * res;
            let first = vein.div_euclid(IVec3::splat(BRICK)) * BRICK;
            let mut gravel_cells = 0;
            for bx in -1..=4 {
                let o = first + IVec3::X * bx * BRICK;
                let brick = deep_brick(&p, o);
                for i in 0..CELLS_PER_BRICK {
                    let k = i as i32;
                    let c = o + IVec3::new(k % BRICK, k / BRICK % BRICK, k / (BRICK * BRICK));
                    let mat = if gravel(&p, c.x, c.y, c.z) { GRAVEL } else { STONE };
                    assert_eq!(brick.get(i), mat);
                    gravel_cells += usize::from(mat == GRAVEL);
                }
            }
            assert!(gravel_cells > 0);
        }
    }

    /// Generation order must not change content or shared faces.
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
        let fwd: Vec<_> = coords.iter().map(|&c| (c, generate_chunk(&p, c).bricks().cloned().collect::<Vec<_>>())).collect();
        let mut rev = coords.clone();
        rev.reverse();
        for c in rev {
            let b: Vec<_> = generate_chunk(&p, c).bricks().cloned().collect();
            let f = &fwd.iter().find(|(k, _)| *k == c).unwrap().1;
            assert_eq!(&b, f, "chunk {c} differs");
        }
    }

    /// The stream's course comes from the seed and stays inside the world:
    /// two seeds run it at least 3 m apart somewhere, every seed keeps its
    /// centre over 4 m from the edges.
    #[test]
    fn stream_course_follows_the_seed() {
        let base = GenParams::default();
        let size = (base.chunks.z * CHUNK) as f32;
        let xs: Vec<f32> = (0..64).map(|i| i as f32 * 10.0).collect();
        let course = |seed: u32| xs.iter().map(|&x| stream_center_z(&GenParams { seed, ..base.clone() }, x)).collect::<Vec<_>>();
        let seeds = [1337u32, 7, 2024, 99];
        for &s in &seeds {
            assert!(course(s).iter().all(|&z| z > 40.0 && z < size - 40.0), "seed {s} leaves the world");
        }
        let (a, b) = (course(seeds[0]), course(seeds[1]));
        let most = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
        assert!(most > 30.0, "two seeds, nearly the same stream: {most} cells apart at most");
    }

    #[test]
    fn vale_has_more_buildable_land_and_fewer_cliffs() {
        for seed in [1337, 7, 91, 2026] {
            let slopes = |scene| {
                let p = GenParams { scene, seed, ..Default::default() };
                let (mut flat, mut steep, mut high) = (0, 0, 0);
                for x in (0..640).step_by(5) {
                    for z in (0..640).step_by(5) {
                        let h = |x, z| relief(&p, x as f32, z as f32, &stream_at(&p, x));
                        let a = h(x, z);
                        if a <= p.water_level as f32 {
                            continue;
                        }
                        let slope = (h(x + 5, z) - a).hypot(h(x, z + 5) - a) / 5.0;
                        flat += i32::from(slope < 0.25);
                        steep += i32::from(slope > 1.0);
                        high = high.max(a as i32);
                    }
                }
                (flat, steep, high)
            };
            let old = slopes(Scene::Wildwood);
            let new = slopes(Scene::Vale);
            println!("seed {seed}, gentle / steep / highest dm: {old:?} -> {new:?}");
            assert!(new.0 > old.0 && new.1 * 2 < old.1 && new.2 > 135);
        }
    }

    #[test]
    fn vale_landings_fit_four_level_floors_without_damming_the_river() {
        for seed in (0..32).chain([91, 1337, 2026, u32::MAX]) {
            for r in [1, 2, 4, 8] {
                let p = GenParams { seed, scene: Scene::Vale, bridge: false, ..GenParams::at_res(r) };
                let pad = vale_landing(&p);
                assert_eq!(pad.x % (20 * r), 0);
                assert_eq!(pad.z % (20 * r), 0);
                for dx in -20..=20 {
                    let x = pad.x + dx * r;
                    for dz in [-20, -13, 0, 8, 20] {
                        assert_eq!(column(&p, x, pad.z + dz * r), (pad.y, GRASS));
                    }
                    let river = stream_center_z(&p, x as f32).round() as i32;
                    assert!(column(&p, x, river).0 < p.wl(), "seed {seed}, x {x}, res {r}");
                }
            }
        }
    }

    #[test]
    fn vale_columns_and_the_stream_meet_the_world_edges() {
        for r in [1, 2, 4, 8] {
            let p = GenParams { scene: Scene::Vale, bridge: false, trees: false, ..GenParams::at_res(r) };
            assert_eq!(Scene::from_id(p.scene.id()), Some(Scene::Vale));
            let far = crate::far::FarLand::new(&p).unwrap();
            for (cx, cz) in [(0, 0), (p.chunks.x - 1, 6), (3, p.chunks.z - 1), (-1, 2), (3, -1)] {
                let heights = column_heights(&p, cx, cz);
                for lx in [0, 9, 22, 31] {
                    let x = cx * CHUNK + lx;
                    for lz in [0, 17, 31] {
                        let z = cz * CHUNK + lz;
                        let col = column(&p, x, z);
                        assert_eq!(heights.surface[lz as usize][lx as usize], col);
                        // The river relief extends unchanged across the
                        // boundary, up to the start of the distant uplift.
                        if x >= -28 * r && z >= -28 * r {
                            assert_eq!(col.0, far.ground_y(x as f32, z as f32) as i32);
                        }
                    }
                }
            }
            for x in [-1, 0, p.size().x - 1, p.size().x] {
                let mid = stream_center_z(&p, x as f32).round() as i32;
                assert!(column(&p, x, mid).0 < p.wl());
            }
        }
    }

    #[test]
    fn wildwood_has_dry_landings_passes_and_pools() {
        for seed in [1337, 42, 0, u32::MAX] {
            let p = GenParams { scene: Scene::Wildwood, seed, trees: false, bridge: false, ..Default::default() };
            assert_eq!(Scene::from_id(p.scene.id()), Some(p.scene));
            let far = crate::far::FarLand::new(&p).unwrap();
            for (cx, cz) in [(0, 4), (19, 9), (7, 19)] {
                let heights = column_heights(&p, cx, cz);
                for lx in [0, 8, 16, 31] {
                    for lz in [0, 8, 16, 31] {
                        assert_eq!(heights.surface[lz as usize][lx as usize], column(&p, cx * CHUNK + lx, cz * CHUNK + lz));
                    }
                }
            }
            let start = stream_center_z(&p, 174.0) as i32 - 49;
            for x in 171..=177 {
                for z in start - 3..=start + 3 {
                    assert_eq!(column(&p, x, z), (p.wl() + 9, GRASS));
                }
            }
            let mut narrow = i32::MAX;
            let mut wide = 0;
            let mut tower = false;
            let mut pass = false;
            for x in (-4..=644).step_by(4) {
                let mid = stream_center_z(&p, x as f32).round() as i32;
                let mut water = 0;
                for dz in (-180..=180).step_by(4) {
                    let z = mid + dz;
                    let h = column(&p, x, z).0;
                    assert_eq!(h, far.ground_y(x as f32, z as f32) as i32);
                    if dz == 0 {
                        assert!(h < p.wl(), "dry stream at {x} on seed {seed}");
                    }
                    if h < p.wl() && dz.abs() < 80 {
                        water += 4;
                    }
                    tower |= h > p.wl() + 70;
                    pass |= dz.abs() > 100 && (p.wl() + 4..p.wl() + 20).contains(&h);
                }
                narrow = narrow.min(water);
                wide = wide.max(water);
            }
            assert!(tower && pass && narrow < 32 && wide > 60);
        }
    }

    #[test]
    fn gorge_stays_open_across_streaming_boundaries() {
        let p = GenParams { scene: Scene::Gorge, trees: false, ..GenParams::default() };
        assert_eq!(Scene::from_id(p.scene.id()), Some(p.scene));
        let far = crate::far::FarLand::new(&p).unwrap();
        for x in [-1, 0, 1, 320, 639, 640, 641] {
            let z = stream_center_z(&p, x as f32).round() as i32;
            assert!(column(&p, x, z).0 < p.wl());
            for offset in -140..=140 {
                assert_eq!(column(&p, x, z + offset).0, far.ground_y(x as f32, (z + offset) as f32) as i32);
            }
        }
    }

    #[test]
    fn highlands_share_shores_across_the_box_and_chunk_loads() {
        let p = GenParams { scene: Scene::Highlands, trees: false, ..GenParams::default() };
        assert_eq!(Scene::from_id(p.scene.id()), Some(p.scene));
        let far = crate::far::FarLand::new(&p).unwrap();
        let mut ponds = 0;
        let mut rocks = 0;
        for x in [-1, 0, 1, 159, 270, 480, 639, 640, 641] {
            for z in (-2..642).step_by(3) {
                let (h, m) = column(&p, x, z);
                assert_eq!(h, far.ground_y(x as f32, z as f32) as i32);
                if h < p.wl() && (z as f32 - stream_center_z(&p, x as f32)).abs() > 120.0 {
                    ponds += 1;
                }
                if m == STONE {
                    rocks += 1;
                }
            }
        }
        assert!(ponds > 0 && rocks > 0);
        let w = generate_world(&p);
        let mid = IVec3::new(320, p.wl() + 14, stream_center_z(&p, 320.0).round() as i32) / CHUNK;
        let coords = [IVec3::new(19, 4, 17), mid, IVec3::new(1, 3, 1)];
        for (c, ch) in generate_chunks(&p, &coords).unwrap() {
            assert!(ch.bricks().eq(w.chunk(c).unwrap().bricks()));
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
