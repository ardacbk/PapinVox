//! Seeded, versioned terrain generator.
//!
//! Generation depends only on (seed, generator version, global coordinates),
//! so chunk load order never changes the result.

use crate::flora::Flora;
use crate::material::ids::*;
use crate::rng::{fbm, hash2};
use crate::world::{Brick, Chunk, EditShape, MaterialId, World, BRICK, CELLS_PER_BRICK, CHUNK};
use crate::RES;
use glam::{IVec2, IVec3};

/// Raised whenever the same seed gives other land: a save made with another
/// version is refused, as its base terrain would not match.
pub const GENERATOR_VERSION: u32 = 14;

#[derive(Clone, Debug)]
pub struct GenParams {
    pub seed: u32,
    /// World size in chunks (X, Y, Z).
    pub chunks: IVec3,
    /// Water surface height in 10 cm units ([`Self::wl`] in cells).
    pub water_level: i32,
    pub trees: bool,
    pub bridge: bool,
    /// Which world to build: the default landscape or the acceptance scene.
    pub scene: Scene,
    /// Winding tunnels through the rock that open here and there in a
    /// hillside ([`crate::caves`]), in the built-in landscapes.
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
    /// The generated landscapes: endless country made from a seed, with
    /// caves where asked for ([`GenParams::caves`]).
    pub fn is_landscape(self) -> bool {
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

    /// Cells between samples of the ground's height: the meadows' hills are
    /// metres wide, and one sample every 10 cm gives them smooth slopes.
    pub(crate) fn height_step(self) -> i32 {
        if self.meadows() {
            RES
        } else {
            1
        }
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

impl Default for AcceptanceLayout {
    fn default() -> Self {
        let b = |x0, y0, z0, x1, y1, z1| (IVec3::new(x0, y0, z0) * RES, IVec3::new(x1, y1, z1) * RES);
        Self {
            ground: 40 * RES,
            reservoir: b(4, 12, 12, 36, 40, 52),
            reservoir_level: 38 * RES,
            dam: b(36, 26, 28, 40, 40, 36),
            channel: b(40, 26, 28, 100, 40, 36),
            basin: b(100, 4, 8, 124, 40, 56),
            deck: b(60, 40, 29, 72, 41, 35),
            post: b(65, 26, 31, 67, 40, 33),
        }
    }
}

/// The default landscape: 64 × 32 × 64 m.
impl Default for GenParams {
    fn default() -> Self {
        Self { seed: 1337, chunks: IVec3::new(20, 10, 20) * RES, water_level: 96, trees: true, bridge: true, scene: Scene::Landscape, caves: false }
    }
}

impl GenParams {
    /// The acceptance scene (12.8 × 6.4 × 6.4 m).
    pub fn acceptance() -> Self {
        Self { chunks: IVec3::new(4, 2, 2) * RES, trees: false, bridge: false, scene: Scene::Acceptance, water_level: 38, ..Self::default() }
    }

    /// The forest scene (12.8 × 6.4 × 6.4 m, the model is 5.6 m high).
    pub fn forest() -> Self {
        Self { chunks: IVec3::new(4, 2, 2) * RES, trees: false, bridge: false, scene: Scene::Forest, water_level: 0, ..Self::default() }
    }

    /// A world of `chunks` made by a registered generator's `scene` (see
    /// [`register_generator`]).
    pub fn custom(scene: Scene, seed: u32, chunks: IVec3) -> Self {
        Self { seed, chunks, trees: false, bridge: false, scene, water_level: 0, caves: false }
    }

    /// The specimen row: 18 trees 7–13 m apart on flat ground, 12.8 m deep,
    /// 19.2 m high.
    pub fn specimens(bare: bool) -> Self {
        let cx = (crate::flora::specimen_row() + CHUNK - 1) / CHUNK;
        Self { chunks: IVec3::new(cx, 6, 4) * RES, trees: true, bridge: false, scene: Scene::Specimens { bare }, water_level: 0, ..Self::default() }
    }

    /// Water surface height in cells.
    pub fn wl(&self) -> i32 {
        self.water_level * RES
    }

    /// World size in cells.
    pub fn size(&self) -> IVec3 {
        self.chunks * CHUNK
    }
}

/// Worlds under 30 m deep (test scenes) have no room for a stream that
/// winds as the seed likes: a fixed course and section, unwarped hills.
pub(crate) fn small_world(p: &GenParams) -> bool {
    p.chunks.z * CHUNK < 300 * RES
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
    let r = RES as f32;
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
    let x = 180 * RES;
    let z = (stream_center_z(p, x as f32) / RES as f32 - 76.) / 20.;
    IVec3::new(x, p.wl() + 9 * RES, z.round() as i32 * 20 * RES)
}

/// The middle of the valley the stream winds in: its course without the
/// small bends, all in 10 cm units.
pub(crate) fn valley_center_z(p: &GenParams, x: f32) -> f32 {
    (p.chunks.z * CHUNK) as f32 / RES as f32 * 0.5 + far_meander(p, x)
}

/// Beyond the world's ends (the distant land, see [`crate::far`]) the
/// stream swings wider. Exactly zero inside the world and for 5 m past its
/// ends, so the world's own terrain does not change.
fn far_meander(p: &GenParams, x: f32) -> f32 {
    let size_x = (p.chunks.x * CHUNK) as f32 / RES as f32;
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

/// The stream at `x` cells (the distant land samples between them).
pub(crate) fn stream_at(p: &GenParams, x: f32) -> StreamAt {
    let r = RES as f32;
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

/// Heights at every cell of a square, sampled every `stride` cells on a
/// lattice fixed in the world and blended between: neighbouring squares,
/// single columns and the far land all get the same ground.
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
        let st = stream_at(p, x * RES as f32);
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

/// The ground's heights (10 cm units) at the cells of a square, its lowest
/// corner at `origin`.
fn heights_at(p: &GenParams, origin: IVec2, side: usize) -> Vec<f32> {
    height_grid(p, origin, side, p.scene.height_step(), 1. / RES as f32, 0., |x, z, st| relief(p, x, z, st))
}

/// Solid cells and top material of the column whose ground is `h` (10 cm
/// units); `around` gives the ground one cell away on its four sides.
fn surface(p: &GenParams, h: f32, around: impl Fn() -> [f32; 4]) -> (i32, MaterialId) {
    let r = RES as f32;
    let cells = (h * r).round() as i32;
    let sand = if p.scene.woodland() { cells < p.wl() } else { cells <= p.wl() + 2 * RES };
    let rock = || match p.scene {
        Scene::Wildwood | Scene::Vale | Scene::Alpine => wildwood_rock(around(), 1.0 / r),
        Scene::Highlands => cells >= 175 * RES,
        Scene::Gorge => cells >= 132 * RES,
        _ => false,
    };
    let top = if sand {
        SAND
    } else if rock() {
        STONE
    } else {
        GRASS
    };
    (cells.max(1), top)
}

/// Terrain height (number of solid cells in the column) and top material.
pub fn column(p: &GenParams, x: i32, z: i32) -> (i32, MaterialId) {
    if let Scene::Specimens { .. } = p.scene {
        return (10 * RES, GRASS);
    }
    // the woodland's rock is told by the slope: the cells around count too
    let ring = i32::from(p.scene.woodland());
    let side = (1 + 2 * ring) as usize;
    let grid = heights_at(p, IVec2::new(x, z) - ring, side);
    let i = grid.len() / 2;
    surface(p, grid[i], || [grid[i + 1], grid[i - 1], grid[i + side], grid[i - side]])
}

/// The ground's height (10 cm units) at (`x`, `z`) (10 cm units), stream
/// valley included, before rounding to cells.
pub(crate) fn relief(p: &GenParams, x: f32, z: f32, st: &StreamAt) -> f32 {
    // the hills' noise is read at gently bent coordinates, so ridges do not
    // all run the same way (domain warping)
    let bend = |salt: u32| if small_world(p) { 0.0 } else { (fbm(p.seed ^ salt, x / 90.0, z / 90.0, 2) - 0.5) * 70.0 };
    let (wx, wz) = (bend(0xD1), bend(0xD2));
    let dz = z - st.zc;
    let at = Place { p, x, z, wx, wz, dz, d: dz.abs() * st.across, st };
    match p.scene {
        Scene::Vale | Scene::Alpine => at.meadows(),
        Scene::Wildwood => at.rock_towers(),
        Scene::Gorge => at.gorge(),
        Scene::Highlands => at.highlands(),
        _ => at.hills(),
    }
}

/// 0 below 0, 1 above 1, level at both ends.
fn ease(v: f32) -> f32 {
    let t = v.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A place whose height is asked, 10 cm units.
struct Place<'a> {
    p: &'a GenParams,
    x: f32,
    z: f32,
    /// How far the hills' noise is bent here.
    wx: f32,
    wz: f32,
    /// From the stream's middle: along z, and across the stream.
    dz: f32,
    d: f32,
    st: &'a StreamAt,
}

impl Place<'_> {
    /// Broad hills and small bumps, both 0..1.
    fn swell(&self) -> (f32, f32) {
        let seed = self.p.seed;
        (fbm(seed, (self.x + self.wx) / 160.0, (self.z + self.wz) / 160.0, 5), fbm(seed ^ 0xABCD, self.x / 23.0, self.z / 23.0, 2))
    }

    /// The stream's bed under the hilly scenes.
    fn bed(&self) -> f32 {
        (self.p.water_level - 18) as f32
    }

    /// Land of height `h` with the stream's smooth trench cut into it.
    fn trench(&self, h: f32) -> f32 {
        let StreamAt { width, bank_lo, bank_hi, .. } = *self.st;
        let bank = if self.dz < 0.0 { bank_lo } else { bank_hi };
        if self.d >= bank {
            return h;
        }
        let valley = self.bed() + (self.d / width).min(1.0) * 6.0;
        valley + (h - valley) * ease((self.d - width) / (bank - width))
    }

    fn hills(&self) -> f32 {
        let (hills, detail) = self.swell();
        self.trench(105.0 + hills * 90.0 + detail * 6.0)
    }

    /// Shallow steps that break into steep, exposed rock near the summit,
    /// and tarns between them.
    fn highlands(&self) -> f32 {
        let (hills, detail) = self.swell();
        // the ridge and the tarn shores bend with the same warp as the hills
        let ridge = 1.0 - (2.0 * hills - 1.0).abs();
        let bench = (ridge * 5.0).clamp(0.0, 5.0);
        let lip = ((bench.fract() - 0.28) * 2.3).clamp(0.0, 1.0);
        let h = 110.0 + (bench.floor() + lip * lip * (3.0 - 2.0 * lip)) * 15.0 + detail * 8.0;
        // connected depressions, with a different axis to the river
        let basins = fbm(self.p.seed ^ 0xb451, (self.x + self.wx + 0.36 * self.z) / 210.0, (self.z + self.wz - 0.36 * self.x) / 150.0, 3);
        let t = ((basins + (detail - 0.5) * 0.07 - 0.26) / 0.25).clamp(0.0, 1.0);
        let bottom = self.bed() + detail * 9.0;
        self.trench(bottom + (h - bottom) * t * t * (3.0 - 2.0 * t))
    }

    /// Opposite banks alternate between sheltered beaches and buttresses;
    /// the stream bed stays open even at the narrowest bends.
    fn gorge(&self) -> f32 {
        let (hills, detail) = self.swell();
        let h = 105.0 + hills * 90.0 + detail * 6.0;
        let bay = (0.5 + (hills - 0.5) * 1.5 + 0.24 * (self.x / 55.0 + self.dz.signum() * 1.6).sin()).clamp(0.0, 1.0);
        let edge = self.st.width * (0.84 + 0.5 * bay) + (detail - 0.5) * 9.0;
        let beach = ((self.d - edge + 10.0) / 26.0).clamp(0.0, 1.0);
        let ledge = ((self.d - edge - 19.0 - 42.0 * bay + (detail - 0.5) * 18.0) / 18.0).clamp(0.0, 1.0);
        let shelf = self.bed() + 7.0 * detail + beach * beach * (3.0 - 2.0 * beach) * 27.0;
        shelf + (h - shelf) * ledge * ledge * (3.0 - 2.0 * ledge)
    }

    /// A forest floor by the water's level between towers of weathered rock.
    fn rock_towers(&self) -> f32 {
        let (hills, detail) = self.swell();
        let (seed, width) = (self.p.seed, self.st.width);
        let level = self.p.water_level as f32;
        // Two intersecting systems of joints cut out buttresses and low
        // passes. The banks can run right up against a wall on either side.
        let u = self.x + self.wx + 0.38 * self.z;
        let v = self.z + self.wz - 0.38 * self.x;
        let joints = fbm(seed ^ 0x7391, u / 92.0, v / 128.0, 3);
        let grit = detail - 0.5;
        let shore = self.d - width + grit * 9.0 + self.wx * 0.21;
        let path = ease((shore - 13.0) / 22.0);
        let rock = joints + grit * 0.09 + (hills - 0.5) * 0.29;
        let face = ease((rock - 0.53) / 0.038) * 36.0 + ease((rock - 0.60) / 0.027) * 32.0 + ease((rock - 0.67) / 0.06) * 29.0;
        let spurs = face * ease((shore - 7.0 + self.wx * 0.8) / 12.0);
        // Off-channel hollows cut through the forest floor to the water table.
        let basin = fbm(seed ^ 0xa312, u / 110.0, v / 95.0, 2);
        let tarn = ease((0.285 - basin) / 0.14) * ease((shore - 37.0) / 27.0);
        let floor = level + 8.0 + grit * 5.0 + path * (6.0 + (hills - 0.5) * 23.0 + grit * 5.0);
        let dry = floor + spurs - tarn * 38.0;
        let bottom = level - 6.0 - 0.36 * width + grit * 4.0;
        let ground = bottom + (dry - bottom) * ease((shore + 11.0) / 23.0);
        // A dry landing with room to turn, even on a seed with steep banks.
        let landing = ((self.x - 174.0).powi(2) + (self.dz + 49.0).powi(2)).sqrt();
        level + 9.0 + (ground - level - 9.0) * ease((landing - 14.0) / 27.0)
    }

    /// Broad folds leave long, gently pitched meadows between the hills;
    /// the stream cuts through them with a shallow, lopsided floodplain.
    fn meadows(&self) -> f32 {
        let (seed, width) = (self.p.seed, self.st.width);
        let u = self.x + self.wx * 0.52;
        let v = self.z + self.wz * 0.52;
        let roll = fbm(seed, u / 354.0, v / 321.0, 2);
        let ridge = fbm(seed ^ 0x7391, (u + 0.31 * v) / 231.0, (v - 0.31 * u) / 382.0, 2);
        let grit = fbm(seed ^ 0xabcd, self.x / 29.0, self.z / 29.0, 2) - 0.5;
        let shore = self.d - width + self.wx * 0.17 + grit * 4.0;
        let bend = if self.dz < 0.0 { self.wx } else { -self.wx };
        let inland = ease((shore - 9.0) / (116.0 + bend));
        let hill = 49.0 * ease((roll - 0.43) / 0.52) + 27.0 * ease((ridge - 0.48) / 0.45);
        let hollow = 18.0 * ease((0.28 - ridge) / 0.21);
        let land = 8.0 + inland * (hill - hollow) + grit * (1.4 + inland * 0.8);
        let bed = -5.0 - width * 0.28 + grit * 2.0;
        // Keep a wet channel through narrow bends, even where the two
        // bank gradients would otherwise meet just above the waterline.
        let channel = ease(self.d / (width * 0.6));
        let ground = bed + (land - bed) * ease((shore + 16.0) / 36.0) * channel;
        // Fade a broad, dry terrace into the bank. Its centre is fixed
        // in world space so the stream's bends cannot tilt the floor.
        let base = self.p.water_level as f32;
        if (self.x - 180.).abs() >= 70. {
            return base + ground;
        }
        let z = vale_landing(self.p).z as f32 / RES as f32;
        let distance = ((self.x - 180.).powi(2) + (self.z - z).powi(2)).sqrt();
        let terrace = (1.0 - ease((distance - 29.0) / 41.0)) * ease((self.dz.abs() - 5.) / 14.);
        base + ground + (9.0 - ground) * terrace
    }
}

#[cfg(test)]
fn cell_material(p: &GenParams, y: i32, h: i32, top: MaterialId, x: i32, z: i32) -> MaterialId {
    if y < h {
        let dirt_depth = (4 + (hash2(p.seed, x / RES, z / RES) % 3) as i32) * RES;
        if y >= h - RES || (p.scene.woodland() && top == STONE) {
            // the top layer is 10 cm thick
            top
        } else if y >= h - dirt_depth {
            if top == SAND {
                SAND
            } else {
                DIRT
            }
        } else {
            deep_material(p, IVec3::new(x, y, z))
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
    // one cell more on every side, for the slopes at the edges
    let side = (CHUNK + 2) as usize;
    let grid = if let Scene::Specimens { .. } = p.scene { vec![] } else { heights_at(p, IVec2::new(cx, cz) * CHUNK - IVec2::ONE, side) };
    for lz in 0..CHUNK {
        for lx in 0..CHUNK {
            let i = (lz + 1) as usize * side + (lx + 1) as usize;
            let cell = match grid.get(i) {
                Some(&h) => surface(p, h, || [grid[i + 1], grid[i - 1], grid[i + side], grid[i - side]]),
                None => column(p, cx * CHUNK + lx, cz * CHUNK + lz),
            };
            heights.surface[lz as usize][lx as usize] = cell;
            // A soil column shares one depth across every brick it
            // crosses. At 1.25 cm this replaces up to 64 hashes.
            let (x, z) = ((cx * CHUNK + lx) / RES, (cz * CHUNK + lz) / RES);
            heights.soil_floor[lz as usize][lx as usize] = cell.0 - (4 + (hash2(p.seed, x, z) % 3) as i32) * RES;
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
    for bz in 0..4 {
        for by in 0..4 {
            for bx in 0..4 {
                let y0 = base.y + by * BRICK;
                let (hmin, hmax) = heights.brick_range[bz as usize][bx as usize];
                let slot = (bx + by * 4 + bz * 16) as usize;
                if y0 + BRICK <= hmin - 8 * RES {
                    *chunk.brick_mut(slot) = Brick::Uniform(deep_material(p, base + IVec3::new(bx, by, bz) * BRICK));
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
    if let Some(caves) = crate::caves::Caves::new(p).filter(|_| p.scene.is_landscape()) {
        caves.carve(c, |lx, lz| heights.surface[lz as usize][lx as usize].0, &mut chunk);
    }
    chunk
}

fn surface_brick(p: &GenParams, heights: &Heights, o: IVec3, bx: i32, bz: i32) -> Brick {
    let deep = deep_material(p, o);
    let mut d = [AIR; CELLS_PER_BRICK];
    for lz in 0..BRICK {
        let z = (bz * BRICK + lz) as usize;
        for lx in 0..BRICK {
            let x = (bx * BRICK + lx) as usize;
            let (h, top) = heights.surface[z][x];
            let sub = if top == SAND { SAND } else { DIRT };
            let skin = if p.scene.woodland() && top == STONE { i32::MIN } else { h - RES };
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
                } else {
                    deep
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

/// The rock under the soil at cell `c`: stone with sparse gravel pockets,
/// 30 × 10 × 30 cm, so every brick is one material.
fn deep_material(p: &GenParams, c: IVec3) -> MaterialId {
    let q = c.div_euclid(IVec3::new(3 * RES, RES, 3 * RES));
    if hash2(p.seed ^ 0x51, q.x + q.y * 7, q.z).is_multiple_of(97) {
        GRAVEL
    } else {
        STONE
    }
}

const _: () = assert!(RES == BRICK, "a 10 cm layer of rock is one brick");

/// Chunk columns made as one piece of work: this many a side. A crown
/// reaches over several columns, and its leaves are worked out once in each
/// piece ([`crate::flora::LeafMasks`]).
const TILE: i32 = 4;

/// The x and z of a chunk column.
type Column = (i32, i32);

/// Base terrain with its plants for the chunk columns `cols`, on all cores:
/// each column with its chunks from the ground up (`None` where `keep` says
/// no), in an order that depends on `cols` alone.
fn columns(p: &GenParams, flora: Option<&Flora>, cols: &[Column], keep: impl Fn(IVec3) -> bool + Sync) -> Vec<(Column, Vec<Option<Chunk>>)> {
    let tile = |&(x, z): &Column| (z.div_euclid(TILE), x.div_euclid(TILE));
    let mut cols = cols.to_vec();
    cols.sort_unstable_by_key(|c| (tile(c), c.1, c.0));
    cols.dedup();
    let tiles: Vec<&[Column]> = cols.chunk_by(|a, b| tile(a) == tile(b)).collect();
    let made = par_map(&tiles, |cols| {
        let mut masks = crate::flora::LeafMasks::new(p, cols);
        let column = |&(cx, cz): &Column| {
            let h = column_heights(p, cx, cz);
            let chunk = |c: IVec3| keep(c).then(|| chunk_from_heights(p, c, &h));
            let mut chunks: Vec<Option<Chunk>> = (0..p.chunks.y).map(|cy| chunk(IVec3::new(cx, cy, cz))).collect();
            if let Some(f) = flora {
                f.draw(p, cx, cz, &mut chunks, &mut masks);
            }
            chunks.iter_mut().flatten().for_each(Chunk::compact);
            ((cx, cz), chunks)
        };
        cols.iter().map(column).collect::<Vec<_>>()
    });
    made.into_iter().flatten().collect()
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
    for ((cx, cz), chunks) in columns(p, flora.as_ref(), &cols, |_| true) {
        for (cy, ch) in chunks.into_iter().enumerate() {
            w.insert_chunk(IVec3::new(cx, cy as i32, cz), ch.expect("whole column"));
        }
    }
    if p.bridge {
        place_bridge(p, &mut w);
    }
    w
}

/// [`generate_world`] for tests: made once for all of them, its chunks
/// shared until a test changes them.
#[cfg(test)]
pub(crate) fn test_world(p: &GenParams) -> World {
    use std::sync::{Arc, LazyLock, Mutex, OnceLock};
    type Made = crate::fasthash::FastMap<String, Arc<OnceLock<World>>>;
    static MADE: LazyLock<Mutex<Made>> = LazyLock::new(Default::default);
    let slot = MADE.lock().unwrap().entry(format!("{p:?}")).or_default().clone();
    slot.get_or_init(|| generate_world(p)).snapshot()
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
    if !p.scene.is_landscape() {
        return None;
    }
    let flora = p.trees.then(|| landscape_flora(p));
    let want: crate::fasthash::FastSet<IVec3> = coords.iter().copied().collect();
    let mut out = vec![];
    // the bridge's columns, up to the highest chunk it writes (its headroom);
    // the chunks above it are plain terrain
    let bridge = p.bridge.then(|| {
        let (x0, x1, z0, z1) = bridge_box(p);
        let (lo, hi) = (IVec3::new(x0 - 1, 0, z0 - 1), IVec3::new(x1, 0, z1));
        let (c0, c1) = (lo.div_euclid(IVec3::splat(CHUNK)).max(IVec3::ZERO), hi.div_euclid(IVec3::splat(CHUNK)).min(p.chunks - IVec3::ONE));
        (c0, c1, (p.water_level + 34) * RES / CHUNK)
    });
    let in_bridge = |c: IVec3| bridge.is_some_and(|(c0, c1, top)| c.x >= c0.x && c.x <= c1.x && c.z >= c0.z && c.z <= c1.z && c.y <= top);
    if let Some((c0, c1, top)) = bridge.filter(|_| coords.iter().any(|&c| in_bridge(c))) {
        let cols: Vec<(i32, i32)> = (c0.z..=c1.z).flat_map(|cz| (c0.x..=c1.x).map(move |cx| (cx, cz))).collect();
        let parts = columns(p, flora.as_ref(), &cols, |c| c.y <= top);
        let mut w = World::new();
        w.mark_all_dirty();
        for ((cx, cz), chunks) in parts {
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
    let cols: Vec<(i32, i32)> = coords.iter().filter(|&&c| !in_bridge(c)).map(|c| (c.x, c.z)).collect();
    for ((cx, cz), chunks) in columns(p, flora.as_ref(), &cols, |c| want.contains(&c) && !in_bridge(c)) {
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

/// The forest scene: the model's 5 cm cells, each (RES / 2)³ cells here.
fn forest_world(p: &GenParams) -> World {
    let ([dx, dy, dz], src) = forest_model();
    let (dx, dy, dz) = (*dx as i32, *dy as i32, *dz as i32);
    let mat = |q: IVec3| -> MaterialId {
        let s = q * 2 / RES;
        if s.x >= dx || s.y >= dy || s.z >= dz {
            return AIR;
        }
        src[(s.x + s.y * dx + s.z * dx * dy) as usize]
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
    let l = AcceptanceLayout::default();
    let inside = |q: IVec3, (lo, hi): (IVec3, IVec3)| q.cmpge(lo).all() && q.cmplt(hi).all();
    let r = RES;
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
    let r = RES;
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
    let r = RES;
    let (x0, x1, z0, z1) = bridge_box(p);
    let deck_y = (p.water_level + 14) * r;
    let half_span = 62 * r;
    let zc = z0 + half_span;
    let rails = |x: i32| x < x0 + r || x >= x1 - r;
    for z in z0..z1 {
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
    for &pz in &[z0 + 4 * r, zc - 20 * r, zc + 20 * r, z1 - 1 - 4 * r] {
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
    let lo = IVec3::new(x0, deck_y.min(0), z0).div_euclid(chunk_size);
    let hi = IVec3::new(x1 - 1, deck_y + 20 * r - 1, z1 - 1).div_euclid(chunk_size);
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
    use super::*;
    use crate::scene::dm;

    /// The forest model arrives whole: every 5 cm model cell is 64 engine
    /// cells, so the material counts are the model's palette counts.
    #[test]
    fn forest_scene_matches_the_model() {
        let counts = generate_world(&GenParams::forest()).material_counts();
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
            assert_eq!(counts.get(&m).copied().unwrap_or(0), n * 64, "material {m}");
        }
        assert!(!counts.contains_key(&WATER));
    }

    #[test]
    fn surface_layers_match_the_cell_definition() {
        for scene in [Scene::Landscape, Scene::Wildwood, Scene::Vale] {
            let p = GenParams { scene, ..Default::default() };
            for (cx, cz) in [(-8, -56), (48, 80), (112, 0), (144, 152)] {
                let h = column_heights(&p, cx, cz);
                for (bx, bz) in [(0, 3), (2, 1)] {
                    let y = h.surface[bz * 8][bx * 8].0;
                    for by in y.div_euclid(BRICK) - RES..=y.div_euclid(BRICK) + 1 {
                        let (bx, bz) = (bx as i32, bz as i32);
                        let o = IVec3::new(cx * CHUNK + bx * BRICK, by * BRICK, cz * CHUNK + bz * BRICK);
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

    /// Generation order must not change content or shared faces.
    #[test]
    fn load_order_independent() {
        let p = GenParams::default();
        let low = p.wl() / CHUNK - 3;
        let mut coords = vec![];
        for z in 0..4 {
            for y in low..low + 6 {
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
        let xs: Vec<f32> = (0..64).map(|i| (i * 10 * RES) as f32).collect();
        let course = |seed: u32| xs.iter().map(|&x| stream_center_z(&GenParams { seed, ..base.clone() }, x)).collect::<Vec<_>>();
        let seeds = [1337u32, 7, 2024, 99];
        for &s in &seeds {
            assert!(course(s).iter().all(|&z| z > 40.0 * RES as f32 && z < size - 40.0 * RES as f32), "seed {s} leaves the world");
        }
        let (a, b) = (course(seeds[0]), course(seeds[1]));
        let most = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / RES as f32;
        assert!(most > 30.0, "two seeds, nearly the same stream: {most} dm apart at most");
    }

    #[test]
    fn vale_has_more_buildable_land_and_fewer_cliffs() {
        for seed in [1337, 7, 91, 2026] {
            let slopes = |scene| {
                let p = GenParams { scene, seed, ..Default::default() };
                let (mut flat, mut steep, mut high) = (0, 0, 0);
                for x in (0..640).step_by(5) {
                    for z in (0..640).step_by(5) {
                        let h = |x: i32, z: i32| relief(&p, x as f32, z as f32, &stream_at(&p, (x * RES) as f32));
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
            let p = GenParams { seed, scene: Scene::Vale, bridge: false, ..Default::default() };
            let pad = vale_landing(&p);
            assert_eq!((pad.x % (20 * RES), pad.z % (20 * RES)), (0, 0));
            for dx in -20..=20 {
                let x = pad.x + dx * RES;
                for dz in [-20, -13, 0, 8, 20] {
                    assert_eq!(column(&p, x, pad.z + dz * RES), (pad.y, GRASS));
                }
                let river = stream_center_z(&p, x as f32).round() as i32;
                assert!(column(&p, x, river).0 < p.wl(), "seed {seed}, x {x}");
            }
        }
    }

    #[test]
    fn vale_columns_and_the_stream_meet_the_world_edges() {
        let p = GenParams { scene: Scene::Vale, bridge: false, trees: false, ..Default::default() };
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
                    // The river relief goes on unchanged across the edge
                    assert_eq!(col.0, far.ground_y(x as f32, z as f32) as i32);
                }
            }
        }
        for x in [-1, 0, p.size().x - 1, p.size().x] {
            let mid = stream_center_z(&p, x as f32).round() as i32;
            assert!(column(&p, x, mid).0 < p.wl());
        }
    }

    #[test]
    fn wildwood_has_dry_landings_passes_and_pools() {
        for seed in [1337, 42, 0, u32::MAX] {
            let p = GenParams { scene: Scene::Wildwood, seed, trees: false, bridge: false, ..Default::default() };
            assert_eq!(Scene::from_id(p.scene.id()), Some(p.scene));
            let far = crate::far::FarLand::new(&p).unwrap();
            for (cx, cz) in [(0, 32), (152, 72), (56, 152)] {
                let heights = column_heights(&p, cx, cz);
                for lx in [0, 8, 16, 31] {
                    for lz in [0, 8, 16, 31] {
                        assert_eq!(heights.surface[lz as usize][lx as usize], column(&p, cx * CHUNK + lx, cz * CHUNK + lz));
                    }
                }
            }
            let start = stream_center_z(&p, (174 * RES) as f32) as i32 - 49 * RES;
            for x in 171..=177 {
                for z in -3..=3 {
                    assert_eq!(column(&p, x * RES, start + z * RES), (p.wl() + 9 * RES, GRASS));
                }
            }
            let mut narrow = i32::MAX;
            let mut wide = 0;
            let mut tower = false;
            let mut pass = false;
            for x in (-4..=644).step_by(4) {
                let x = x * RES;
                let mid = stream_center_z(&p, x as f32).round() as i32;
                let mut water = 0;
                for dz in (-180..=180).step_by(4) {
                    let z = mid + dz * RES;
                    let h = column(&p, x, z).0;
                    assert_eq!(h, far.ground_y(x as f32, z as f32) as i32);
                    if dz == 0 {
                        assert!(h < p.wl(), "dry stream at {x} on seed {seed}");
                    }
                    if h < p.wl() && dz.abs() < 80 {
                        water += 4;
                    }
                    tower |= h > p.wl() + 70 * RES;
                    pass |= dz.abs() > 100 && (p.wl() + 4 * RES..p.wl() + 20 * RES).contains(&h);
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
        for x in [-1, 0, 1, 2560, 5119, 5120, 5121] {
            let z = stream_center_z(&p, x as f32).round() as i32;
            assert!(column(&p, x, z).0 < p.wl());
            for offset in -140..=140 {
                assert_eq!(column(&p, x, z + offset * RES).0, far.ground_y(x as f32, (z + offset * RES) as f32) as i32);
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
        for x in [-1, 0, 1, 1272, 2160, 3840, 5119, 5120, 5121] {
            for z in (-16..5136).step_by(24) {
                let (h, m) = column(&p, x, z);
                assert_eq!(h, far.ground_y(x as f32, z as f32) as i32);
                if h < p.wl() && (z as f32 - stream_center_z(&p, x as f32)).abs() > 120.0 * RES as f32 {
                    ponds += 1;
                }
                if m == STONE {
                    rocks += 1;
                }
            }
        }
        assert!(ponds > 0 && rocks > 0);
    }

    /// A chunk made on its own (a checkpoint load) equals the same chunk of
    /// the whole world.
    #[test]
    fn single_chunks_agree_with_the_world() {
        for scene in [Scene::Landscape, Scene::Highlands] {
            let p = GenParams { scene, chunks: IVec3::new(40, 80, 80), ..Default::default() };
            let world = generate_world(&p);
            let some: Vec<IVec3> = world.chunk_coords().copied().filter(|c| c.y > 8).step_by(97).collect();
            for (c, chunk) in generate_chunks(&p, &some).expect("landscape chunks") {
                assert!(chunk.bricks().eq(world.chunk(c).unwrap().bricks()), "{c}");
            }
        }
    }

    #[test]
    fn world_has_terrain_and_water() {
        let p = GenParams { chunks: dm(1, 6, 20), trees: false, bridge: false, ..Default::default() };
        let w = generate_world(&p);
        let counts = w.material_counts();
        assert!(counts.get(&STONE).copied().unwrap_or(0) > 0);
        assert!(counts.get(&WATER).copied().unwrap_or(0) > 0, "stream must contain water");
    }
}
