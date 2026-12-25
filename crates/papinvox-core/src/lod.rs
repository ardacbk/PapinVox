//! Coarser copies of the world for what is far from the camera.
//!
//! Level `L` (1, 2, …) has cells `2^L` fine cells wide. Each level is a fixed
//! box of cells, its *window*, that holds the window below it and reaches
//! further out. Inside the finer window a coarse cell is made from the eight
//! cells under it ([`coarse_cell`]); outside it the cells come from a
//! [`FarTerrain`] (a distant landscape), or stay air. The renderer draws a
//! pixel from the finest level whose cells are still about a pixel wide
//! there, so a distant hillside costs as many steps as a near one and shows
//! whole cells instead of a blur of sub-pixel ones.
//!
//! Coarse levels are only drawn: nothing simulates on them, saves leave them
//! out, and changes of the fine world reach them through [`Lod::update`].

use crate::crew::map;
use crate::material::{blocks_ray, ids, is_falling, is_foliage, is_water, FIRST_CUSTOM};
use crate::raycast::{GpuGrid, Upload};
use crate::world::{Brick, Chunk, MaterialId, World, AIR, BRICK, BRICKS_PER_AXIS, CELLS_PER_BRICK, CHUNK};
use glam::{IVec2, IVec3};
use std::sync::Arc;

/// Most coarse levels (the renderer has room for this many).
pub const MAX_LEVELS: usize = 7;

/// How far, in a level's own cells, the camera sees that level before the
/// next coarser one takes over, at 1080p and a 70° view (a cell is then
/// about a pixel). Windows reach this far past the fine world on every side.
pub const HANDOVER_CELLS: i32 = 768;

/// Windows start and end on multiples of this many cells, so that half a
/// window is whole chunks of the next level.
const ALIGN: i32 = 2 * CHUNK;

/// A distant landscape: the cells outside the fine world.
pub trait FarTerrain: Send + Sync {
    /// The chunks `cy` of chunk column (`cx`, `cz`) of level `shift` (cells
    /// `2^shift` fine cells wide), None where a chunk is all air. Give them
    /// out compact ([`Chunk::compact`], then [`Chunk::shared`]): the windows
    /// keep the very chunks.
    fn column(&self, shift: u32, cx: i32, cz: i32, cy: std::ops::Range<i32>) -> Vec<Option<Arc<Chunk>>>;
    /// The highest fine cell anything reaches (ground, water, plants) over
    /// the fine-cell columns from `lo` up to `hi` (exclusive).
    fn top(&self, lo: IVec2, hi: IVec2) -> i32;
    /// The lowest chunk row of fine chunk column (`cx`, `cz`) that may hold
    /// a cave, None where none can: the near window keeps the rock round
    /// it, as round a dug one.
    fn hollow(&self, _cx: i32, _cz: i32) -> Option<i32> {
        None
    }
}

/// A distant landscape as the player changed it: the changed fine chunks
/// (past the fine world, or over and under it) replace the land's own cells
/// at every level whose cells they fill whole.
pub struct Edited<'a> {
    far: &'a dyn FarTerrain,
    edits: &'a World,
    /// The changed chunk rows of each fine chunk column.
    cols: crate::fasthash::FastMap<(i32, i32), Vec<i32>>,
}

impl<'a> Edited<'a> {
    pub fn new(far: &'a dyn FarTerrain, edits: &'a World) -> Self {
        let mut cols: crate::fasthash::FastMap<(i32, i32), Vec<i32>> = Default::default();
        for c in edits.chunk_coords() {
            cols.entry((c.x, c.z)).or_default().push(c.y);
        }
        for rows in cols.values_mut() {
            rows.sort_unstable();
        }
        Self { far, edits, cols }
    }
}

/// The `(CHUNK >> shift)³` cells of chunk `ch` at level `shift`, made the
/// way [`shrink_brick`] makes them.
fn shrink_chunk(ch: &Chunk, shift: u32) -> Vec<MaterialId> {
    let mut n = CHUNK as usize;
    let mut cells: Vec<MaterialId> = (0..n * n * n).map(|i| ch.get(IVec3::new((i % n) as i32, ((i / n) % n) as i32, (i / (n * n)) as i32))).collect();
    for _ in 0..shift {
        let h = n / 2;
        let mut out = vec![AIR; h * h * h];
        for z in 0..h {
            for y in 0..h {
                for x in 0..h {
                    let m = std::array::from_fn(|k| cells[(2 * x + (k & 1)) + (2 * y + ((k >> 1) & 1)) * n + (2 * z + (k >> 2)) * n * n]);
                    out[x + y * h + z * h * h] = coarse_cell(m);
                }
            }
        }
        (cells, n) = (out, h);
    }
    cells
}

impl FarTerrain for Edited<'_> {
    fn hollow(&self, cx: i32, cz: i32) -> Option<i32> {
        self.far.hollow(cx, cz)
    }

    fn column(&self, shift: u32, cx: i32, cz: i32, cy: std::ops::Range<i32>) -> Vec<Option<Arc<Chunk>>> {
        let mut out = self.far.column(shift, cx, cz, cy.clone());
        // past a chunk a cell, a changed chunk is less than one of them
        if self.cols.is_empty() || shift > 5 {
            return out;
        }
        let span = 1 << shift;
        let n = CHUNK >> shift;
        let mut touched = vec![false; out.len()];
        for fz in cz * span..(cz + 1) * span {
            for fx in cx * span..(cx + 1) * span {
                let Some(rows) = self.cols.get(&(fx, fz)) else { continue };
                for &fy in rows {
                    let o = (IVec3::new(fx, fy, fz) * CHUNK) >> shift as i32;
                    let row = o.y.div_euclid(CHUNK);
                    if !cy.contains(&row) {
                        continue;
                    }
                    let l = o.rem_euclid(IVec3::splat(CHUNK));
                    let cells = shrink_chunk(self.edits.chunk(IVec3::new(fx, fy, fz)).unwrap(), shift);
                    let i = (row - cy.start) as usize;
                    let ch = Arc::make_mut(out[i].get_or_insert_default());
                    for (k, &m) in cells.iter().enumerate() {
                        let k = k as i32;
                        ch.set(l + IVec3::new(k % n, (k / n) % n, k / (n * n)), m);
                    }
                    touched[i] = true;
                }
            }
        }
        for (ch, t) in out.iter_mut().zip(touched) {
            if t {
                if let Some(ch) = ch {
                    let mut own = std::mem::take(Arc::make_mut(ch));
                    own.compact();
                    *ch = own.shared();
                }
            }
        }
        out
    }

    fn top(&self, lo: IVec2, hi: IVec2) -> i32 {
        let (c0, c1) = (lo.div_euclid(IVec2::splat(CHUNK)), (hi - IVec2::ONE).div_euclid(IVec2::splat(CHUNK)));
        let built = self
            .cols
            .iter()
            .filter(|(&(x, z), _)| (c0.x..=c1.x).contains(&x) && (c0.y..=c1.y).contains(&z))
            .filter_map(|(_, rows)| rows.last())
            .map(|&y| (y + 1) * CHUNK)
            .max()
            .unwrap_or(0);
        self.far.top(lo, hi).max(built)
    }
}

/// Where a level lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelSpec {
    /// Cells are `2^shift` fine cells wide.
    pub shift: u32,
    /// Lowest cell of the window in this level's cells (the fine cell at
    /// `origin << shift`); a multiple of 64.
    pub origin: IVec3,
    /// Size of the window in this level's cells; multiples of 64.
    pub dims: IVec3,
}

/// A level's GPU form. Its box ends a little over the highest cells (the
/// window's own top is a bound, often far above them): rays above the land
/// leave it at once instead of crossing empty groups. What is built higher
/// later makes it grow ([`Level::grow`]).
fn level_grid(world: &World, spec: &LevelSpec) -> GpuGrid {
    grid_up_to(world, spec, top_of(world) + 2 * CHUNK)
}

/// The end of the highest chunk there is of a level's land, in its cells.
fn top_of(world: &World) -> i32 {
    world.chunk_coords().map(|c| (c.y + 1) * CHUNK).max().unwrap_or(0)
}

/// The GPU form of a level's window up to the height `top` (its cells).
fn grid_up_to(world: &World, spec: &LevelSpec, top: i32) -> GpuGrid {
    let mut dims = spec.dims;
    dims.y = (align_up(IVec3::splat(top)).y - spec.origin.y).clamp(ALIGN, spec.dims.y);
    GpuGrid::from_world(world, spec.origin / BRICK, dims / BRICK)
}

/// A level that has to grow gets this much room over what was built, fine
/// cells (8 m): a tower goes up through it for a while before the level is
/// laid out again.
const GROWTH: i32 = 80 * crate::RES;

impl LevelSpec {
    fn end(&self) -> IVec3 {
        self.origin + self.dims
    }
}

/// One coarse level: its cells and their GPU form.
pub struct Level {
    pub spec: LevelSpec,
    pub world: World,
    pub grid: GpuGrid,
}

impl Level {
    /// Make room for the bricks `changed` (global, of this level) that were
    /// built over its box, if there are any. True when it grew: its grid is
    /// another one then.
    fn grow(&mut self, changed: &[IVec3]) -> bool {
        let end = self.grid.origin_brick.y + self.grid.dims.y;
        let built = |b: &&IVec3| b.y >= end && self.world.brick(**b).is_some_and(|b| *b != Brick::Empty);
        let Some(high) = changed.iter().filter(built).map(|b| b.y + 1).max() else { return false };
        let top = align_up(IVec3::splat(high * BRICK + (GROWTH >> self.spec.shift))).y;
        self.spec.dims.y = self.spec.dims.y.max(top - self.spec.origin.y);
        self.grid = grid_up_to(&self.world, &self.spec, top);
        true
    }
}

/// What came of an edit in the levels ([`Lod::update`]).
#[derive(Default)]
pub struct LodUpdate {
    /// The GPU uploads, by level.
    pub uploads: Vec<(usize, Upload)>,
    /// Something was built higher than a level went, and it grew: all of
    /// them are to be sent anew, and the uploads say nothing then.
    pub grown: bool,
}

/// The coarse levels of a world, finest first.
#[derive(Default)]
pub struct Lod {
    pub levels: Vec<Level>,
}

fn align_down(v: IVec3) -> IVec3 {
    v.div_euclid(IVec3::splat(ALIGN)) * ALIGN
}

fn align_up(v: IVec3) -> IVec3 {
    (v + IVec3::splat(ALIGN - 1)).div_euclid(IVec3::splat(ALIGN)) * ALIGN
}

/// The windows for a fine world of `fine` cells from the origin. Without a
/// distant landscape the levels are shrunk copies of the fine world, as many
/// as its far corners need. With one, each window reaches
/// [`HANDOVER_CELLS`] past the fine world (wherever the camera is in it, its
/// level is drawn until its cells are a pixel), up to `reach` fine cells
/// across.
pub fn plan(fine: IVec3, far: Option<(&dyn FarTerrain, i32)>) -> Vec<LevelSpec> {
    plan_at(fine, far, IVec2::new(fine.x, fine.z) / 2)
}

/// Plan the distant windows around a travelling eye, in fine cells. The
/// editable grid keeps its world coordinates when it leaves a window.
pub fn plan_at(fine: IVec3, far: Option<(&dyn FarTerrain, i32)>, centre: IVec2) -> Vec<LevelSpec> {
    let mut out = vec![];
    let (mut lo, mut hi) = (IVec3::ZERO, fine);
    let diagonal = fine.as_vec3().length();
    if far.is_none() && diagonal <= HANDOVER_CELLS as f32 {
        return out; // small enough that its cells stay under a pixel to its far end
    }
    for shift in 1..=MAX_LEVELS as u32 {
        // the finer window in this level's cells, rounded outwards
        let plo = lo.div_euclid(IVec3::splat(2));
        let phi = (hi + IVec3::ONE).div_euclid(IVec3::splat(2));
        let (wlo, whi) = match far {
            None => (plo, phi),
            Some((terrain, _)) => {
                let half = ((fine.x.max(fine.z) / 2) >> shift) + HANDOVER_CELLS;
                let c = centre >> shift as i32;
                let mut lo_xz = c - IVec2::splat(half);
                let mut hi_xz = c + IVec2::splat(half);
                if shift > 1 {
                    lo_xz = lo_xz.min(IVec2::new(plo.x, plo.z));
                    hi_xz = hi_xz.max(IVec2::new(phi.x, phi.z));
                }
                let top = (terrain.top(lo_xz << shift as i32, hi_xz << shift as i32) >> shift) + 2;
                (IVec3::new(lo_xz.x, plo.y.min(0), lo_xz.y), IVec3::new(hi_xz.x, phi.y.max(top), hi_xz.y))
            }
        };
        let (wlo, whi) = (align_down(wlo), align_up(whi));
        out.push(LevelSpec { shift, origin: wlo, dims: whi - wlo });
        (lo, hi) = (wlo, whi);
        let done = match far {
            None => (HANDOVER_CELLS << shift) as f32 > diagonal,
            Some((_, reach)) => ((whi.x - wlo.x) as i64) << shift >= reach as i64,
        };
        if done {
            break;
        }
    }
    out
}

/// Wood and leaves: they stay in a coarse cell even when they fill only one
/// of its eight children, so trunks and crowns keep their outline far away.
fn thin(m: MaterialId) -> bool {
    use ids::*;
    matches!(
        m,
        LOG | BARK_BIRCH
            | BARK_PINE
            | BARK_PLANE
            | HEARTWOOD
            | POST
            | BEAM_X
            | BEAM_Z
            | LEAVES
            | LEAVES_PINK
            | LEAVES_COPPER
            | LEAVES_PINE
            | LEAVES_BIRCH
            | LEAVES_AUTUMN
            | LEAVES_WILLOW
            | LEAVES_LIME
    ) || (m >= FIRST_CUSTOM && is_foliage(m))
}

/// The most frequent of `m` that `keep` accepts (ties: the first), AIR if none.
fn majority(m: &[MaterialId], keep: impl Fn(MaterialId) -> bool) -> MaterialId {
    let mut best = (0, AIR);
    for (i, &x) in m.iter().enumerate() {
        if !keep(x) || m[..i].contains(&x) {
            continue;
        }
        let n = m[i..].iter().filter(|&&y| y == x).count();
        if n > best.0 {
            best = (n, x);
        }
    }
    best.1
}

/// One coarse cell from its eight children (`x + 2y + 4z`):
/// * half or more of them stop rays: solid, with the material most of the
///   children on top show (a meadow stays green over its dirt);
/// * else two or more of wood and leaves: those (thin trunks stay);
/// * else water where water and ground fill half of it (a lake keeps its
///   level and its shore), standing or falling, whichever is more;
/// * else air (flowers and pebbles go, the ground does not grow a cell).
pub fn coarse_cell(m: [MaterialId; 8]) -> MaterialId {
    if m[1..].iter().all(|&x| x == m[0]) {
        let x = m[0];
        return if blocks_ray(x) && !is_foliage(x) || thin(x) || is_water(x) { x } else { AIR };
    }
    let solid = m.iter().filter(|&&x| blocks_ray(x)).count();
    if solid >= 4 {
        // per column of two children, the upper one if it is solid, else the lower
        let tops: [MaterialId; 4] = std::array::from_fn(|k| {
            let (x, z) = (k & 1, k >> 1);
            let (lower, upper) = (m[x + 4 * z], m[x + 2 + 4 * z]);
            if blocks_ray(upper) {
                upper
            } else {
                lower
            }
        });
        // A partly exposed turf layer is still the surface over its dirt.
        // Voting the soil through makes orange stripes migrate up slopes
        // each time the renderer changes level.
        if tops.contains(&ids::GRASS) && tops.iter().all(|&v| matches!(v, AIR | ids::GRASS | ids::DIRT)) {
            return ids::GRASS;
        }
        let top = majority(&tops, blocks_ray);
        return if top != AIR { top } else { majority(&m, blocks_ray) };
    }
    // One leaf or twig in eight is the gap between leaves: kept, a crown
    // would grow by a cell at every level and stand far off as a solid ball.
    // Trunks and posts run on through the cell above or beside.
    let leaves = m.iter().filter(|&&x| is_foliage(x)).count();
    let wood = m.iter().filter(|&&x| thin(x) && !is_foliage(x)).count();
    if leaves + wood >= 2 {
        // (twigs show through a crown only close by)
        return if leaves * 2 >= wood { majority(&m, |x| thin(x) && is_foliage(x)) } else { majority(&m, |x| thin(x) && !is_foliage(x)) };
    }
    let water = m.iter().filter(|&&x| is_water(x)).count();
    if water > 0 && water + solid >= 4 {
        let falls = m.iter().filter(|&&x| is_falling(x)).count();
        return if falls * 2 > water { majority(&m, is_falling) } else { ids::WATER };
    }
    AIR
}

fn plain(b: Option<&Brick>) -> Option<MaterialId> {
    match b {
        None | Some(Brick::Empty) => Some(AIR),
        Some(Brick::Uniform(m)) => Some(*m),
        _ => None,
    }
}

/// The coarse brick `b` (global, of the level above `src`) from the eight
/// bricks of `src` under it.
pub fn shrink_brick(src: &World, b: IVec3) -> Brick {
    // The 2x2x2 block always belongs to one 4x4x4 chunk. Look it up
    // once, including for negative coordinates at the edge of a window.
    let Some(chunk) = src.chunk(b.div_euclid(IVec3::splat(2))) else { return Brick::Empty };
    let local = b.rem_euclid(IVec3::splat(2)) * 2;
    let start = (local.x + 4 * local.y + 16 * local.z) as usize;
    let kids = [0, 1, 4, 5, 16, 17, 20, 21].map(|i| Some(chunk.brick(start + i)));
    if let Some(m0) = plain(kids[0]) {
        if kids.iter().all(|&k| plain(k) == Some(m0)) {
            let m = coarse_cell([m0; 8]);
            return if m == AIR { Brick::Empty } else { Brick::Uniform(m) };
        }
    }
    let mut out = Box::new([AIR; CELLS_PER_BRICK]);
    for (k, kid) in kids.iter().enumerate() {
        let off = IVec3::new(k as i32 & 1, (k as i32 >> 1) & 1, k as i32 >> 2) * 4;
        let dense;
        let cells: &[MaterialId; CELLS_PER_BRICK] = match kid {
            Some(Brick::Mixed(d)) => d,
            Some(Brick::Packed(p)) => {
                dense = p.unpack();
                &dense
            }
            _ => {
                let m = coarse_cell([plain(*kid).unwrap_or(AIR); 8]);
                for z in 0..4 {
                    for y in 0..4 {
                        let row = (off.x + (off.y + y) * BRICK + (off.z + z) * BRICK * BRICK) as usize;
                        out[row..row + 4].fill(m);
                    }
                }
                continue;
            }
        };
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let i = (2 * x + 2 * y * BRICK + 2 * z * BRICK * BRICK) as usize;
                    let (s, l) = (BRICK as usize, (BRICK * BRICK) as usize);
                    let m = [cells[i], cells[i + 1], cells[i + s], cells[i + s + 1], cells[i + l], cells[i + l + 1], cells[i + l + s], cells[i + l + s + 1]];
                    out[((off.x + x) + (off.y + y) * BRICK + (off.z + z) * BRICK * BRICK) as usize] = coarse_cell(m);
                }
            }
        }
    }
    let mut b = Brick::Mixed(out);
    b.compact();
    b
}

/// Brick `l` (0..64) of chunk `c` as a global brick coordinate.
fn brick_in_chunk(c: IVec3, l: usize) -> IVec3 {
    c * BRICKS_PER_AXIS + IVec3::new(l as i32 % 4, (l as i32 / 4) % 4, l as i32 / 16)
}

/// Make the cells of level `spec` from the finer `src` (its window from
/// `src_lo` up to `src_hi`, in its cells) and the distant landscape.
#[allow(clippy::too_many_arguments)] // the finer level, the window, and what to build it from
fn build_level(
    src: &World,
    src_lo: IVec3,
    src_hi: IVec3,
    home: IVec3,
    spec: LevelSpec,
    far: Option<&dyn FarTerrain>,
    old: Option<(LevelSpec, World)>,
) -> World {
    let c0 = spec.origin.div_euclid(IVec3::splat(CHUNK));
    let c1 = spec.end().div_euclid(IVec3::splat(CHUNK));
    // Keep a CPU copy over the editable area too. A coarser window that
    // still sees home must inherit its trees and edits when the finer
    // window follows the camera elsewhere.
    let home_end = align_up((home + IVec3::ONE) / 2) / CHUNK;
    let mut cols: Vec<(i32, i32)> = (c0.z..c1.z).flat_map(|z| (c0.x..c1.x).map(move |x| (x, z))).collect();
    for z in 0..home_end.z {
        for x in 0..home_end.x {
            if !(c0.x..c1.x).contains(&x) || !(c0.z..c1.z).contains(&z) {
                cols.push((x, z));
            }
        }
    }
    // a brick of this level is under the finer window when its 16³ source
    // cells are (windows are aligned so that bricks never straddle)
    let inside = |b: IVec3| {
        let lo = b * 2 * BRICK;
        let hi = lo + IVec3::splat(2 * BRICK);
        (lo.cmpge(src_lo).all() && hi.cmple(src_hi).all()) || (lo.cmpge(IVec3::ZERO).all() && hi.cmple(home).all())
    };
    // the chunks a column of a window from c0 to c1 holds, if any
    let rows = |c0: IVec3, c1: IVec3, cx: i32, cz: i32| {
        let window = (c0.x..c1.x).contains(&cx) && (c0.z..c1.z).contains(&cz);
        let in_home = (0..home_end.x).contains(&cx) && (0..home_end.z).contains(&cz);
        let y0 = if in_home { c0.y.min(0) } else { c0.y };
        let y1 = match (window, in_home) {
            (true, true) => c1.y.max(home_end.y),
            (true, false) => c1.y,
            (false, true) => home_end.y,
            (false, false) => return None,
        };
        Some(y0..y1)
    };
    let old = old.map(|(spec, mut world)| {
        // what it cannot lend goes before the new land is made
        world.chunks.retain(|c, _| rows(c0, c1, c.x, c.z).is_some());
        (spec.origin.div_euclid(IVec3::splat(CHUNK)), spec.end().div_euclid(IVec3::splat(CHUNK)), world)
    });
    let parts = map(&cols, |&(cx, cz)| {
        let mut out = vec![];
        let Some(ys) = rows(c0, c1, cx, cz) else { return out };
        let (y0, y1) = (ys.start, ys.end);
        // the old window held this column: the same land (nothing of it
        // was over the old window's top, a bound of the land in it)
        if let Some((o0, o1, w)) = &old {
            if let Some(o) = rows(*o0, *o1, cx, cz).filter(|o| o.start <= y0) {
                return (y0..y1.min(o.end)).filter_map(|cy| Some((IVec3::new(cx, cy, cz), w.shared_chunk(IVec3::new(cx, cy, cz))?.clone()))).collect();
            }
        }
        let mut far_chunks: Option<Vec<Option<Arc<Chunk>>>> = None;
        for cy in y0..y1 {
            let c = IVec3::new(cx, cy, cz);
            let under = (0..64).filter(|&l| inside(brick_in_chunk(c, l))).count();
            let mut chunk = if under == 64 {
                None
            } else {
                let fc = far_chunks.get_or_insert_with(|| far.map_or_else(|| vec![None; (y1 - y0) as usize], |f| f.column(spec.shift, cx, cz, y0..y1)));
                fc[(cy - y0) as usize].take()
            };
            if under > 0 {
                let mut ch = chunk.map_or_else(Chunk::default, Arc::unwrap_or_clone);
                for l in 0..64 {
                    let b = brick_in_chunk(c, l);
                    if inside(b) {
                        *ch.brick_mut(l) = shrink_brick(src, b);
                    }
                }
                ch.compact();
                chunk = Some(ch.shared());
            }
            if let Some(ch) = chunk {
                if !(ch.is_collapsed() && *ch.brick(0) == Brick::Empty) {
                    out.push((c, ch));
                }
            }
        }
        out
    });
    drop(old);
    World::of_chunks(parts) // (the completed grid goes up once)
}

/// The distant landscape in fine cells (a level with `shift` 0) around
/// `centre` (fine cells, x and z), about `half` cells each way: what a
/// walker outside the fine world sees up close. The fine world's own
/// columns stay empty (its grid draws them). The chunks of `edits` (the
/// land as the player changed it) replace the landscape's. `old`, an
/// earlier window of the same land and its cells, lends the columns it
/// holds (most of them when the eye moved a few metres): only the rest are
/// generated.
/// None when nothing of the landscape is in it.
pub fn near_level(fine: IVec3, far: &dyn FarTerrain, centre: IVec2, half: i32, edits: Option<&World>, old: Option<(LevelSpec, World)>) -> Option<Level> {
    let lo = align_down(IVec3::new(centre.x - half, 0, centre.y - half));
    let hi = align_up(IVec3::new(centre.x + half, 0, centre.y + half));
    let built = edits.and_then(|e| e.chunk_coords().map(|c| c.y + 1).max()).unwrap_or(0);
    let top = (far.top(IVec2::new(lo.x, lo.z), IVec2::new(hi.x, hi.z)).div_euclid(CHUNK) + 1).max(built);
    // land dug out under height 0 is drawn too
    let base = edits.and_then(|e| e.chunk_coords().map(|c| c.y).min()).unwrap_or(0).min(0);
    let home = fine.div_euclid(IVec3::splat(CHUNK));
    let in_home = |x: i32, z: i32| (0..home.x).contains(&x) && (0..home.z).contains(&z);
    let (c0, c1) = (lo / CHUNK, hi / CHUNK);
    // the fine world's own columns are its grid's, but what was built over
    // its top or dug under its floor is here
    let over_home: crate::fasthash::FastSet<(i32, i32)> =
        edits.map(|e| e.chunk_coords().filter(|c| in_home(c.x, c.z) && (c.y < 0 || c.y >= home.y)).map(|c| (c.x, c.z)).collect()).unwrap_or_default();
    let cols: Vec<(i32, i32)> =
        (c0.z..c1.z).flat_map(|z| (c0.x..c1.x).map(move |x| (x, z))).filter(|&(x, z)| !in_home(x, z) || over_home.contains(&(x, z))).collect();
    let deep = |ch: &Chunk| ch.is_collapsed() && matches!(ch.brick(0), Brick::Uniform(m) if blocks_ray(*m));
    // Stone round a dug chunk is kept, down to a chunk under it, in its
    // column and the eight beside it: from a cave a ray goes sideways and
    // down into the rock, which left out would show the sky through it.
    let mut dug: crate::fasthash::FastMap<(i32, i32), i32> = Default::default();
    for c in edits.iter().flat_map(|e| e.chunk_coords()) {
        for (dx, dz) in (-1..=1).flat_map(|dx| (-1..=1).map(move |dz| (dx, dz))) {
            let low = dug.entry((c.x + dx, c.z + dz)).or_insert(i32::MAX);
            *low = (*low).min(c.y - 1);
        }
    }
    // and so is the rock round a cave
    let ring: Vec<(i32, i32)> = (c0.z - 1..=c1.z).flat_map(|z| (c0.x - 1..=c1.x).map(move |x| (x, z))).collect();
    let hollows = map(&ring, |&(x, z)| far.hollow(x, z));
    for (&(x, z), low) in ring.iter().zip(hollows) {
        let Some(low) = low else { continue };
        for (dx, dz) in (-1..=1).flat_map(|dx| (-1..=1).map(move |dz| (dx, dz))) {
            let at = dug.entry((x + dx, z + dz)).or_insert(i32::MAX);
            *at = (*at).min(low - 1);
        }
    }
    let lent = old.as_ref().map(|(spec, w)| (spec.origin.div_euclid(IVec3::splat(CHUNK)), spec.end().div_euclid(IVec3::splat(CHUNK)), w));
    let parts = map(&cols, |&(cx, cz)| {
        // chunk row `base + i` in slot i
        let home_col = in_home(cx, cz);
        let need = dug.get(&(cx, cz)).map(|&y| y.max(base));
        // a column the old window cut above the rock now wanted is made again
        let lent = lent.filter(|(a, b, w)| {
            !home_col && (a.x..b.x).contains(&cx) && (a.z..b.z).contains(&cz) && need.is_none_or(|y| y >= top || w.chunk(IVec3::new(cx, y, cz)).is_some())
        });
        let mut chunks = match lent {
            Some((a, b, w)) => {
                let mut v = vec![None; (top.max(b.y) - base) as usize];
                for (i, slot) in v.iter_mut().enumerate().skip((a.y - base).max(0) as usize) {
                    *slot = w.shared_chunk(IVec3::new(cx, base + i as i32, cz)).cloned();
                }
                v
            }
            _ if home_col => vec![None; (top - base) as usize],
            _ => far.column(0, cx, cz, base..top),
        };
        if let Some(e) = edits {
            for (i, slot) in chunks.iter_mut().enumerate() {
                let cy = base + i as i32;
                if home_col && (0..home.y).contains(&cy) {
                    continue;
                }
                if let Some(ch) = e.shared_chunk(IVec3::new(cx, cy, cz)) {
                    *slot = Some(ch.clone());
                }
            }
        }
        // the stone under the lowest chunk with a surface in it is left out:
        // the ground above it stops every ray first
        let floor = chunks.iter().position(|c| c.as_ref().is_none_or(|ch| !deep(ch))).unwrap_or(0) as i32;
        let mut floor = (floor - 1).max(0);
        if lent.is_some() || home_col {
            // it starts where the old window cut it
            floor = chunks.iter().position(Option::is_some).unwrap_or(0) as i32;
        }
        if let Some(y) = need {
            floor = floor.min(y - base);
        }
        let out: Vec<(IVec3, Arc<Chunk>)> =
            chunks.into_iter().enumerate().skip(floor as usize).filter_map(|(i, ch)| Some((IVec3::new(cx, base + i as i32, cz), ch?))).collect();
        (base + floor, out)
    });
    // thousands of chunks are freed on another thread
    if let Some(old) = old {
        crate::crew::discard(old);
    }
    let bottom = parts.iter().filter(|p| !p.1.is_empty()).map(|p| p.0).min()?;
    let ceiling = parts.iter().flat_map(|p| &p.1).map(|(c, _)| c.y + 1).max().unwrap_or(0);
    let w = World::of_chunks(parts.into_iter().map(|p| p.1).collect());
    let origin = IVec3::new(lo.x, align_down(IVec3::splat(bottom * CHUNK)).y, lo.z);
    // Reserve at least two storeys of sky over the highest occupied
    // row.
    let headroom = 2 * crate::RES;
    let end = IVec3::new(hi.x, align_up(IVec3::splat((ceiling + headroom) * CHUNK)).y, hi.z);
    let spec = LevelSpec { shift: 0, origin, dims: end - origin };
    let grid = GpuGrid::from_world(&w, spec.origin / BRICK, spec.dims / BRICK);
    Some(Level { spec, world: w, grid })
}

impl Lod {
    /// Build the levels `specs` (from [`plan`]) over the fine world (`fine`
    /// cells from the origin).
    pub fn build(fine_world: &World, fine: IVec3, specs: &[LevelSpec], far: Option<&dyn FarTerrain>) -> Self {
        Self::build_lending(fine_world, fine, specs, far, vec![])
    }

    /// [`Self::build`], taking from `old` (the cells of
    /// earlier levels over the same land, kept up to date with the fine
    /// world: [`Self::take_cells`]) every chunk column it holds whole: when
    /// the eye moved, most of each window. What a level does not take is
    /// freed before it is built, so that the old land and the new are never
    /// both in memory.
    pub fn build_lending(fine_world: &World, fine: IVec3, specs: &[LevelSpec], far: Option<&dyn FarTerrain>, mut old: Vec<(LevelSpec, World)>) -> Self {
        let mut levels: Vec<Level> = vec![];
        let mut home = fine;
        for spec in specs {
            let old = old.iter().position(|(s, _)| s.shift == spec.shift).map(|i| old.swap_remove(i));
            let world = match levels.last() {
                None => build_level(fine_world, IVec3::ZERO, fine, home, *spec, far, old),
                Some(p) => build_level(&p.world, p.spec.origin, p.spec.end(), home, *spec, far, old),
            };
            home = align_up((home + IVec3::ONE) / 2);
            let grid = level_grid(&world, spec);
            levels.push(Level { spec: *spec, world, grid });
        }
        Self { levels }
    }

    /// Take the cells of every level out, for [`Self::build_lending`]. The
    /// GPU forms stay (the renderer may still be sending them), but the
    /// levels cannot follow edits any more.
    pub fn take_cells(&mut self) -> Vec<(LevelSpec, World)> {
        self.levels.iter_mut().map(|l| (l.spec, std::mem::take(&mut l.world))).collect()
    }

    /// The levels' windows and copies of their cells (cheap: see
    /// [`World::snapshot`]).
    pub fn cells(&self) -> Vec<(LevelSpec, World)> {
        self.levels.iter().map(|l| (l.spec, l.world.snapshot())).collect()
    }

    /// The levels of these windows and their cells (as built before: see
    /// [`crate::cache`]), their GPU forms made on all cores.
    pub fn from_levels(levels: Vec<(LevelSpec, World)>) -> Self {
        let grids = map(&levels, |(spec, world)| level_grid(world, spec));
        let levels = levels.into_iter().zip(grids).map(|((spec, world), grid)| Level { spec, world, grid }).collect();
        Self { levels }
    }

    /// Bring the levels up to date after the fine bricks `dirty` (global)
    /// changed: each coarse brick over a changed one is made again, level by
    /// level, while something still changes.
    pub fn update(&mut self, fine_world: &World, dirty: &[IVec3]) -> LodUpdate {
        let mut out = LodUpdate::default();
        let mut changed: Vec<IVec3> = dirty.to_vec();
        for i in 0..self.levels.len() {
            let mut parents: Vec<IVec3> = changed.iter().map(|b| b.div_euclid(IVec3::splat(2))).collect();
            parents.sort_unstable_by_key(|p| (p.z, p.y, p.x));
            parents.dedup();
            let (finer, rest) = self.levels.split_at_mut(i);
            let level = &mut rest[0];
            let src = finer.last().map_or(fine_world, |l| &l.world);
            let mut next = vec![];
            for p in parents {
                if level.world.put_brick(p, shrink_brick(src, p)) {
                    next.push(p);
                }
            }
            if next.is_empty() {
                break;
            }
            if level.grow(&next) {
                out.grown = true;
            } else {
                out.uploads.push((i, level.grid.update(&level.world, &next)));
            }
            changed = next;
        }
        out
    }

    /// Bytes the levels take on the GPU (group tables and brick pools).
    pub fn gpu_bytes(&self) -> usize {
        self.levels.iter().map(|l| (l.grid.groups.len() + l.grid.pool_words()) * 4).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RES;
    use ids::{DIRT, FLOWER_RED, GRASS, LEAVES, LOG, SAND, STONE, WATER, WATERFALL, WHITEWATER};

    #[test]
    fn coarse_cells_keep_ground_level_thin_wood_and_the_lake() {
        // a flat meadow cut halfway: grass over dirt, air above
        let half = [DIRT, DIRT, GRASS, GRASS, DIRT, DIRT, GRASS, GRASS];
        assert_eq!(coarse_cell(half), GRASS, "the top shows");
        assert_eq!(coarse_cell([DIRT, DIRT, AIR, AIR, DIRT, DIRT, GRASS, AIR]), GRASS, "turf on a slope survives the dirt vote");
        // a single grass child is a bump, not ground
        assert_eq!(coarse_cell([GRASS, AIR, AIR, AIR, AIR, AIR, AIR, AIR]), AIR);
        // a trunk a cell wide stays, the end of a twig does not
        assert_eq!(coarse_cell([AIR, LOG, AIR, LOG, AIR, AIR, AIR, AIR]), LOG);
        assert_eq!(coarse_cell([AIR, AIR, AIR, LOG, AIR, AIR, AIR, AIR]), AIR);
        assert_eq!(coarse_cell([LEAVES, LOG, AIR, LOG, AIR, AIR, AIR, AIR]), LEAVES);
        // leaves keep the outline of a crown without widening it
        assert_eq!(coarse_cell([AIR, LEAVES, AIR, AIR, LEAVES, AIR, AIR, AIR]), LEAVES);
        assert_eq!(coarse_cell([AIR, LEAVES, AIR, AIR, AIR, AIR, AIR, AIR]), AIR);
        // a flower does not
        assert_eq!(coarse_cell([FLOWER_RED, AIR, AIR, AIR, AIR, AIR, AIR, AIR]), AIR);
        // the water's surface half way up a cell: water, not a raised lake
        assert_eq!(coarse_cell([WATER, WATER, AIR, AIR, WATER, WATER, AIR, AIR]), WATER);
        assert_eq!(coarse_cell([WATER, AIR, AIR, AIR, AIR, AIR, AIR, AIR]), AIR);
        // a shore: sand under water
        assert_eq!(coarse_cell([SAND, SAND, WATER, WATER, SAND, WATER, WATER, WATER]), WATER);
        // a fall one cell deep, in the air and where it comes down
        assert_eq!(coarse_cell([WATERFALL, AIR, WATERFALL, AIR, WATERFALL, AIR, WATERFALL, AIR]), WATERFALL);
        assert_eq!(coarse_cell([WATERFALL, AIR, WHITEWATER, AIR, WHITEWATER, AIR, WHITEWATER, AIR]), WHITEWATER);
        assert_eq!(coarse_cell([WATER, WATER, WATERFALL, AIR, WATER, WATER, WATERFALL, AIR]), WATER);
    }

    fn slab_world(top: i32) -> World {
        let mut w = World::new();
        w.fill_box(IVec3::ZERO, IVec3::new(64, top, 64), DIRT);
        w.fill_box(IVec3::new(0, top - 2, 0), IVec3::new(64, top, 64), GRASS);
        w.compact_all();
        w
    }

    #[test]
    fn a_shrunk_world_keeps_its_surface_and_follows_edits() {
        let fine = IVec3::new(64, 64, 64);
        let mut w = slab_world(20);
        // a world this small is all fine cells to the eye: no levels
        assert!(plan(fine, None).is_empty());
        let specs = [LevelSpec { shift: 1, origin: IVec3::ZERO, dims: IVec3::splat(64) }];
        let mut lod = Lod::build(&w, fine, &specs, None);
        let l1 = &lod.levels[0].world;
        assert_eq!(l1.material(IVec3::new(5, 9, 5)), GRASS);
        assert_eq!(l1.material(IVec3::new(5, 10, 5)), AIR);
        assert_eq!(l1.material(IVec3::new(5, 3, 5)), DIRT);
        // dig a pit: the coarse levels follow, only over the dug bricks
        let (_, changes) = w.apply_edit(1, crate::world::EditShape::Box { min: IVec3::new(16, 8, 16), max: IVec3::new(32, 20, 32) }, AIR);
        assert!(!changes.bricks.is_empty());
        let dirty = w.drain_dirty_bricks();
        let done = lod.update(&w, &dirty);
        assert!(!done.grown && !done.uploads.is_empty() && done.uploads[0].0 == 0);
        assert_eq!(lod.levels[0].world.material(IVec3::new(10, 6, 10)), AIR);
        assert_eq!(lod.levels[0].world.material(IVec3::new(4, 6, 4)), DIRT);
        // the same as building it again
        let again = crate::crew::work(crate::crew::Background::Coarse, || Lod::build(&w, fine, &specs, None));
        for (a, b) in lod.levels.iter().zip(&again.levels) {
            assert_eq!(a.world.content_hash(), b.world.content_hash(), "level {}", a.spec.shift);
        }
    }

    /// A level's box ends a little over the land it was built with, and its
    /// window at the top of the world: what is built higher is drawn too.
    #[test]
    fn a_tower_built_over_the_levels_shows_in_all_of_them() {
        let mut w = slab_world(20);
        let specs = [1, 2].map(|shift| LevelSpec { shift, origin: IVec3::ZERO, dims: IVec3::splat(64) });
        let mut lod = Lod::build(&w, IVec3::new(64, 128, 64), &specs, None);
        let mut grown = 0;
        let high = 128 + 2 * GROWTH;
        for y in (20..high).step_by(16) {
            let (min, max) = (IVec3::new(24, y, 24), IVec3::new(40, y + 16, 40));
            w.fill_box(min, max, STONE);
            let (lo, hi) = (min / BRICK, (max - 1) / BRICK);
            let dirty: Vec<IVec3> = (lo.y..=hi.y).flat_map(|y| (lo.x..=hi.x).flat_map(move |x| (lo.z..=hi.z).map(move |z| IVec3::new(x, y, z)))).collect();
            grown += i32::from(lod.update(&w, &dirty).grown);
            for l in &lod.levels {
                // (looked at from the side)
                let s = l.spec.shift;
                let eye = glam::Vec3::new(-10., ((y + 8) >> s) as f32 + 0.5, (32 >> s) as f32 + 0.5);
                let hit = l.grid.raycast(eye, glam::Vec3::X, 1000).hit();
                assert_eq!(hit.map(|h| h.cell.x), Some(24 >> s), "level {s}, {y} cells up");
            }
        }
        assert!((1..=4).contains(&grown), "laid out {grown} times");
        // the box still ends not far over the top
        for l in &lod.levels {
            let over = (l.grid.origin_brick.y + l.grid.dims.y) * BRICK - (high >> l.spec.shift);
            assert!((0..=(GROWTH >> l.spec.shift) + 2 * ALIGN).contains(&over), "level {}: {over} cells of air", l.spec.shift);
        }
    }

    #[test]
    fn a_window_looking_back_keeps_edits_outside_its_finer_window() {
        let fine = IVec3::splat(64);
        let mut w = slab_world(20);
        let specs = [
            LevelSpec { shift: 1, origin: IVec3::new(-128, 0, 0), dims: IVec3::splat(64) },
            LevelSpec { shift: 2, origin: IVec3::new(-64, 0, 0), dims: IVec3::new(128, 64, 64) },
        ];
        let mut lod = Lod::build(&w, fine, &specs, None);
        let sample = IVec3::new(5, 4, 5);
        assert_eq!(lod.levels[1].world.material(sample), GRASS);
        w.apply_edit(1, crate::world::EditShape::Box { min: IVec3::new(16, 0, 16), max: IVec3::new(32, 24, 32) }, AIR);
        let dirty = w.drain_dirty_bricks();
        lod.update(&w, &dirty);
        assert_eq!(lod.levels[1].world.material(sample), AIR);
    }

    /// A flat distant landscape: ground up to `h` fine cells everywhere.
    struct Flat(i32);

    impl FarTerrain for Flat {
        fn column(&self, shift: u32, cx: i32, cz: i32, cy: std::ops::Range<i32>) -> Vec<Option<Arc<Chunk>>> {
            let top = self.0 >> shift;
            let _ = (cx, cz);
            cy.map(|y| {
                let y0 = y * CHUNK;
                (y0 < top).then(|| {
                    let mut ch = Chunk::default();
                    for l in 0..64 {
                        let by = y0 + (l as i32 / 4) % 4 * BRICK;
                        if by + BRICK <= top {
                            *ch.brick_mut(l) = Brick::Uniform(STONE);
                        } else if by < top {
                            let mut d = Box::new([AIR; CELLS_PER_BRICK]);
                            for (i, m) in d.iter_mut().enumerate() {
                                if (i as i32 / BRICK) % BRICK < top - by {
                                    *m = STONE;
                                }
                            }
                            *ch.brick_mut(l) = Brick::Mixed(d);
                        }
                    }
                    ch.compact();
                    ch.shared()
                })
            })
            .collect()
        }
        fn top(&self, _: IVec2, _: IVec2) -> i32 {
            self.0
        }
    }

    #[test]
    fn windows_nest_and_the_far_land_meets_the_fine_world() {
        let fine = IVec3::new(128, 64, 128);
        let w = slab_world(20);
        let far = Flat(20);
        let specs = plan(fine, Some((&far, 40_000)));
        let away = IVec2::new(-200_000, 150_000);
        let shifted = plan_at(fine, Some((&far, 40_000)), away);
        for (home, travel) in specs.iter().zip(&shifted) {
            let eye = away >> travel.shift as i32;
            assert!((travel.origin.x..travel.end().x).contains(&eye.x) && (travel.origin.z..travel.end().z).contains(&eye.y));
            assert!((travel.dims.x - home.dims.x).abs() <= ALIGN && (travel.dims.z - home.dims.z).abs() <= ALIGN);
        }
        for pair in specs.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            assert!(b.origin.cmple(a.origin / 2).all() && (b.origin + b.dims).cmpge((a.origin + a.dims) / 2).all(), "{a:?} in {b:?}");
        }
        for s in &specs {
            assert_eq!(s.origin % ALIGN, IVec3::ZERO);
            assert_eq!(s.dims % ALIGN, IVec3::ZERO);
            assert!(s.dims.x >= 2 * HANDOVER_CELLS);
        }
        assert!((specs.last().unwrap().dims.x << specs.last().unwrap().shift) >= 40_000);
        let lod = Lod::build(&w, fine, &specs, Some(&far));
        let l1 = &lod.levels[0].world;
        // in the fine world (shrunk) and just outside it (far land): one level ground
        assert_eq!(l1.material(IVec3::new(30, 9, 30)), GRASS);
        assert_eq!(l1.material(IVec3::new(-30, 9, 30)), STONE);
        assert_eq!(l1.material(IVec3::new(-30, 10, 30)), AIR);
    }

    /// Levels built again round a moved eye from the old ones' columns
    /// hold the land a fresh build does.
    #[test]
    fn levels_built_from_the_old_ones_match_fresh_ones() {
        use crate::gen::GenParams;
        let p = GenParams { chunks: IVec3::splat(80), ..Default::default() };
        let far = crate::far::FarLand::new(&p).unwrap();
        let far = Some(&far as &dyn FarTerrain);
        let fine_world = crate::gen::generate_world(&p);
        let fine = p.size();
        let reach = 50_000;
        let a = IVec2::new(fine.x / 2, fine.z / 2);
        let b = a + IVec2::new(500, 300);
        let old = Lod::build(&fine_world, fine, &plan_at(fine, far.map(|f| (f, reach)), a), far);
        let specs = plan_at(fine, far.map(|f| (f, reach)), b);
        let fresh = Lod::build(&fine_world, fine, &specs, far);
        let lent = Lod::build_lending(&fine_world, fine, &specs, far, old.cells());
        for (k, (f, l)) in fresh.levels.iter().zip(&lent.levels).enumerate() {
            assert_eq!(f.spec, l.spec);
            let (mut same, mut all) = (0, 0);
            for c in f.world.chunk_coords().chain(l.world.chunk_coords()) {
                for i in (0..CHUNK * CHUNK * CHUNK).step_by(61) {
                    let q = c * CHUNK + IVec3::new(i % CHUNK, (i / CHUNK) % CHUNK, i / (CHUNK * CHUNK));
                    all += 1;
                    same += usize::from(f.world.material(q) == l.world.material(q));
                }
            }
            // a coarser level takes the finer one's cells where it covers
            // it, and the old one's where it covered them: the same land,
            // a few trees' leaves drawn a little differently
            let agree = same as f32 / all as f32;
            println!("level {k}: {:.4} of the cells agree", agree);
            assert!(if k == 0 { same == all } else { agree > 0.99 }, "level {k}: {agree}");
        }
    }

    /// The near window holds the far land's ground and trees in fine
    /// cells, leaves the fine world to its grid, and sits on the ground.
    #[test]
    fn the_near_window_is_the_far_land_in_fine_cells() {
        use crate::gen::GenParams;
        let p = GenParams::default();
        let far = crate::far::FarLand::new(&p).unwrap();
        let fine = p.size();
        let m = 10 * RES;
        let centre = IVec2::new(fine.x + 40 * m, fine.z / 2);
        let first = near_level(fine, &far, centre, 10 * m, None, None); // draws the tree shapes once
        let t = std::time::Instant::now();
        let near = near_level(fine, &far, centre + IVec2::new(8 * m, 0), 10 * m, None, None).expect("land in the window");
        let fresh = t.elapsed().as_secs_f32() * 1000.0;
        let t = std::time::Instant::now();
        let lent = near_level(fine, &far, centre + IVec2::new(8 * m, 0), 10 * m, None, first.map(|l| (l.spec, l.world))).unwrap();
        println!("{:.0} ms with the last window's columns", t.elapsed().as_secs_f32() * 1000.0);
        assert_eq!(lent.spec, near.spec, "the same window");
        assert_eq!(lent.grid.groups.len(), near.grid.groups.len());
        for c in near.world.chunk_coords() {
            for i in (0..CHUNK * CHUNK * CHUNK).step_by(97) {
                let p = c * CHUNK + IVec3::new(i % CHUNK, (i / CHUNK) % CHUNK, i / (CHUNK * CHUNK));
                assert_eq!(lent.world.material(p), near.world.material(p), "the same land at {p}");
            }
        }
        assert_eq!(lent.world.chunk_coords().count(), near.world.chunk_coords().count());
        let centre = centre + IVec2::new(8 * m, 0);
        println!(
            "near window {:?} cells, built in {fresh:.0} ms, {:.1} MB on the GPU",
            near.spec.dims,
            (near.grid.groups.len() + near.grid.pool_words()) as f32 * 4.0 / 1e6
        );
        assert_eq!(near.spec.shift, 0);
        let ground = far.ground_y(centre.x as f32, centre.y as f32) as i32;
        assert!(near.spec.origin.y < ground && near.spec.origin.y + near.spec.dims.y > ground, "{:?} around ground {ground}", near.spec);
        assert!(blocks_ray(near.world.material(IVec3::new(centre.x, ground - 1, centre.y))), "ground under the centre");
        assert!(near.world.chunk(IVec3::new(fine.x / CHUNK - 1, ground / CHUNK, fine.z / CHUNK / 2)).is_none(), "the fine world is left to its grid");
    }

    /// A cave dug outside the home box keeps its walls in the near window:
    /// the rock round it, left out under untouched ground, is kept beside
    /// and under the dug chunks, so no ray from inside gets out.
    #[test]
    fn a_cave_dug_past_the_box_keeps_its_walls() {
        use crate::gen::GenParams;
        let p = GenParams::default();
        let far = crate::far::FarLand::new(&p).unwrap();
        let fine = p.size();
        let m = 10 * RES;
        let centre = IVec2::new(fine.x + 40 * m, fine.z / 2);
        let ground = far.ground_y(centre.x as f32, centre.y as f32) as i32;
        // a chamber of whole chunks (0.8 m) 3 m under the ground: its walls
        // are the chunks round it, which nothing changed
        let lo = IVec3::new(centre.x - m, ground - 5 * m, centre.y - m).div_euclid(IVec3::splat(CHUNK)) * CHUNK;
        let hi = lo + IVec3::splat(2 * CHUNK);
        let mut edits = World::new();
        let (c0, c1) = (lo.div_euclid(IVec3::splat(CHUNK)), (hi - IVec3::ONE).div_euclid(IVec3::splat(CHUNK)));
        for cz in c0.z..=c1.z {
            for cx in c0.x..=c1.x {
                for (i, ch) in far.column(0, cx, cz, c0.y..c1.y + 1).into_iter().enumerate() {
                    edits.insert_shared_chunk(IVec3::new(cx, c0.y + i as i32, cz), ch.expect("rock under the ground"));
                }
            }
        }
        edits.fill_box(lo, hi, AIR);
        let near = near_level(fine, &far, centre, 8 * m, Some(&edits), None).expect("land in the window");
        assert_eq!(near.world.material(lo + CHUNK), AIR, "the chamber is dug");
        let mut open = vec![];
        for z in lo.z - 1..=hi.z {
            for y in lo.y - 1..=hi.y {
                for x in lo.x - 1..=hi.x {
                    let c = IVec3::new(x, y, z);
                    let inside = c.cmpge(lo).all() && c.cmplt(hi).all();
                    if !inside && !blocks_ray(near.world.material(c)) {
                        open.push(c);
                    }
                }
            }
        }
        assert!(open.is_empty(), "{} cells of the walls open, as {:?}", open.len(), &open[..open.len().min(4)]);
    }

    /// Natural caves in the far land are drawn in the near window with
    /// their walls: every cell beside a cave's air is in the window, so no
    /// ray from inside one meets a hole.
    #[test]
    fn natural_caves_keep_their_walls_in_the_near_window() {
        use crate::gen::GenParams;
        let p = GenParams { caves: true, ..Default::default() };
        let far = crate::far::FarLand::new(&p).unwrap();
        let fine = p.size();
        let (mut caves, mut mouths) = (0, 0);
        // window after window along the land, until one has a mouth in it
        for k in 0..40 {
            if caves > 10_000 && mouths > 0 {
                break;
            }
            let centre = IVec2::new(fine.x + (300 + 110 * k) * RES, fine.z / 2 + 70 * k * RES);
            let near = near_level(fine, &far, centre, 50 * RES, None, None).expect("land in the window");
            let mut grounds = crate::fasthash::FastMap::default();
            let present = |c: IVec3| near.world.chunk(c.div_euclid(IVec3::splat(CHUNK))).is_some();
            for c in near.world.chunk_coords().collect::<Vec<_>>() {
                if near.world.chunk(c).unwrap().is_collapsed() {
                    continue;
                }
                for i in 0..CHUNK * CHUNK * CHUNK {
                    let q = c * CHUNK + IVec3::new(i % CHUNK, (i / CHUNK) % CHUNK, i / (CHUNK * CHUNK));
                    if near.world.material(q) != AIR {
                        continue;
                    }
                    let ground = *grounds.entry((q.x, q.z)).or_insert_with(|| far.ground_y(q.x as f32 + 0.5, q.z as f32 + 0.5) as i32);
                    if q.y >= ground - 2 {
                        continue;
                    }
                    if near.world.material(q + IVec3::Y * 4) == AIR && q.y + 4 >= ground {
                        mouths += 1;
                    }
                    caves += 1;
                    for d in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                        // past the window's sides the next level draws the land
                        let n = q + d;
                        let inside = n.x >= near.spec.origin.x && n.z >= near.spec.origin.z && n.x < near.spec.end().x && n.z < near.spec.end().z;
                        assert!(!inside || present(n), "the cave at {q} opens into a hole at {n}");
                    }
                }
            }
        }
        println!("{caves} cave cells, {mouths} under a mouth");
        assert!(caves > 10_000, "{caves} cave cells");
        assert!(mouths > 0, "no cave opens to the sky");
    }
}
