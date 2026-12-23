//! Mass-conserving volumetric water on a 20 cm grid.
//!
//! * A water cell covers 2×2×2 sub-cells of 10 cm, each of them one brick of
//!   the world. Volume is an integer: one open sub-cell holds [`UNIT`] = 64,
//!   a fully open cell 512.
//! * Geometry per water cell (cached, invalidated by world edits): open sub-cells
//!   in the lower and upper layer, and the open area (0..4 sub-cell pairs) of its
//!   +x/+y/+z faces. The −faces are the neighbour's +faces, so both sides of a
//!   face always use the same opening.
//! * One step (30 Hz) = two passes, each computed from a snapshot and applied
//!   as a batch (result independent of iteration order):
//!   1. down: release the lower face budget before the upper face
//!      draws on it. Transfer the carried vertical momentum with the
//!      volume and intercept the fraction covered by a moving surface.
//!   2. sideways, per face: `Δlevel/10` plus a persistent flux (the "virtual
//!      pipe" model: the flux keeps 127/128 of its value and gains with the head
//!      difference each step), scaled by the face opening and capped at a
//!      quarter of the source and a quarter of the target's free space.
//!      A submerged full cell takes the level of its column's surface
//!      (hydrostatic pressure), so the whole depth carries flow, not just the
//!      top layer.
//!
//!   Every unit leaves one cell and enters another: the total is exact, cells
//!   never go negative or over capacity.
//! * Only cells that changed (and their neighbours) stay active. Generated water
//!   starts asleep; edits wake the cells they touch.
//! * Rendering keeps using the solid grid: each changed water cell fills its
//!   lower, then upper layer of open sub-cells to a flat height (whole cell
//!   rows) with WATER and writes AIR above. Falling volume fills connected
//!   vertical columns of whole voxels instead.

mod cascade;
mod chunks;
mod show;
mod tally;

use crate::material::{blocks_ray, ids::WATER};
use crate::world::{Brick, CellRun, Cells, ChangeSet, Chunk, EditShape, MaterialId, World, AIR, BRICK, CHUNK};
use crate::RES;
use glam::{IVec3, Vec3};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Volume of one open 10 cm sub-cell.
pub const UNIT: u16 = 64;
/// Volume of a fully open water cell.
pub const FULL: u16 = 8 * UNIT;
/// Water cells per chunk axis (one world chunk).
const WC: i32 = CHUNK / 2;
const UNKNOWN: u16 = 0xFFFF;
/// Cells to show that are looked at in one piece of work, and faces
/// between cells.
const SHOWN_PER_PART: usize = 1024;
const SIDES_PER_PART: usize = 2048;
/// Parcels in the air followed, and paths foretold, in one piece of work.
const FLIGHTS_PER_PART: usize = 256;
const PATHS_PER_PART: usize = 32;
/// No display of this cell is known to be in the world.
pub(crate) const UNSHOWN: u32 = u32::MAX;
/// Level units per water cell height.
const LEVEL: i32 = 1024;
/// Sideways flux = Δlevel / SPREAD_DIV (in volume units; 0.5 volume per level unit, H = 5).
const SPREAD_DIV: i32 = 10;
/// Cells holding less than this do not spread sideways (no endless thin films).
const MIN_SPREAD: u16 = 8;
/// Fixed-point scale of the persistent face flux.
pub(crate) const FLUX_ONE: i32 = 256;
/// Flux gained per step per level unit of head, in 1/FLUX_ONE units
/// (PIPE_GAIN_NUM / PIPE_GAIN_DEN). The physical pipe model gives ≈ 7.0 for
/// 20 cm cells at 30 Hz; a quarter of that keeps the explicit update stable
/// for water columns up to ~7 m deep (waves travel at half speed).
const PIPE_GAIN_NUM: i32 = 7;
const PIPE_GAIN_DEN: i32 = 4;
/// Flux kept from the last step: 127/128, a light friction (sloshing dies
/// down within a few seconds; less damping lets a channel carry more).
const PIPE_KEEP_NUM: i32 = 127;
const PIPE_KEEP_DEN: i32 = 128;
/// Search budget when displacing water out of a filled cell.
const DISPLACE_BUDGET: usize = 100_000;

const NEIGH: [IVec3; 6] = [IVec3::Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z, IVec3::NEG_Y];

/// Solid cells along the side of a water cell.
const SIDE: i32 = 2 * RES;
/// Solid cells in a sub-cell.
const SUB_CELLS: i32 = RES * RES * RES;
// a sub-cell is a brick: its openings are read off one
const _: () = assert!(RES == BRICK);

/// Water cell containing solid cell `p`.
pub fn wcell(p: IVec3) -> IVec3 {
    p.div_euclid(IVec3::splat(SIDE))
}

/// `v.floor().as_ivec3()` for coordinates in the world, without a call
/// into the maths library for each axis.
#[inline]
fn floor(v: Vec3) -> IVec3 {
    let down = |v: f32| {
        let whole = v as i32;
        whole - i32::from(whole as f32 > v)
    };
    IVec3::new(down(v.x), down(v.y), down(v.z))
}

fn key(w: IVec3) -> (i32, i32, i32) {
    (w.x, w.y, w.z)
}

/// Offset that makes 21-bit packed coordinates non-negative.
const PK_OFF: i64 = 1 << 20;

/// Cell + one bit packed into a u64 whose order is the tuple order
/// (x, y, z, bit): sorting packed keys walks cells in the same order as
/// sorting tuples, only faster. Water cells span ±1M per axis.
#[inline]
fn pk(w: IVec3, bit: u8) -> u64 {
    let c = |v: i32| (v as i64 + PK_OFF) as u64 & 0x1F_FFFF;
    c(w.x) << 43 | c(w.y) << 22 | c(w.z) << 1 | bit as u64
}

#[inline]
fn unpk(k: u64) -> (IVec3, u8) {
    let c = |s: u32| (((k >> s) & 0x1F_FFFF) as i64 - PK_OFF) as i32;
    (IVec3::new(c(43), c(22), c(1)), (k & 1) as u8)
}

pub(crate) struct WChunk {
    pub(crate) vol: Vec<u16>,
    pub(crate) geo: Vec<u16>,
    /// What was written last to show each cell ([`show::Still`], or a mark
    /// for falling water), [`UNSHOWN`] when the world may differ (derived,
    /// not state).
    pub(crate) shown: Vec<u32>,
    /// Cells holding water.
    pub(crate) wet: u32,
    /// [`Water::rev`] at the last volume change in this chunk.
    pub(crate) rev: u64,
}

impl WChunk {
    pub(crate) fn new() -> Self {
        let n = (WC * WC * WC) as usize;
        Self { vol: vec![0; n], geo: vec![UNKNOWN; n], shown: vec![UNSHOWN; n], wet: 0, rev: 0 }
    }
}

#[derive(Default, Clone, Debug)]
pub struct WaterStats {
    pub steps: u64,
    pub active_last: usize,
    pub active_max: usize,
    pub step_us_last: u64,
    pub step_us_max: u64,
    /// Units moved in the last step.
    pub moved_last: u64,
    /// The slowest display update (fine-cell writes), µs.
    pub display_us_max: u64,
    pub cells_written: u64,
    pub rejected_no_room: u64,
    /// Units that could not be displaced anywhere (counted as sink; should stay 0).
    pub displace_lost: u64,
    /// Time spent building the field from the world grid.
    pub init_us: u64,
}

/// Decoded per-cell geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Geo {
    /// open sub-cells in the lower / upper layer (0..4)
    lo: u16,
    hi: u16,
    /// open area of the +x, +y, +z faces (0..4)
    face: [u16; 3],
    /// A falling section here needs the solid mask, even if every
    /// 10 cm sub-cell is more than half open.
    partial: bool,
}

impl Geo {
    fn pack(&self) -> u16 {
        self.lo | self.hi << 3 | self.face[0] << 6 | self.face[1] << 9 | self.face[2] << 12 | (u16::from(self.partial) << 15)
    }
    fn unpack(g: u16) -> Self {
        Geo { lo: g & 7, hi: (g >> 3) & 7, face: [(g >> 6) & 7, (g >> 9) & 7, (g >> 12) & 7], partial: g >> 15 != 0 }
    }
    fn cap(&self) -> u16 {
        (self.lo + self.hi) * UNIT
    }
}

/// Water thrown up by a splash, in flight (state). It is taken out of the
/// surface cells where a body enters and put back into the column it lands
/// in, so the surface dips where the spray came from and fills where it falls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flight {
    pub units: u16,
    /// Launch point (global solid cells) and velocity (cells per second).
    pub from: Vec3,
    pub vel: Vec3,
    pub launch: u64,
    /// Tick it lands at.
    pub land: u64,
    /// Source water cell and destination (search start).
    /// [`Self::EXTERNAL`] denotes a tool supply or a drain out of the world.
    pub src: IVec3,
    pub to: IVec3,
}

/// What a parcel meets on its way through one tick.
struct Met<'a> {
    start: Vec3,
    end: Vec3,
    ground: Option<crate::raycast::Hit>,
    /// The body before the ground, the normal of its face and the point.
    struck: Option<(&'a crate::body::VoxelBody, Vec3, Vec3)>,
    /// The nearer of the two: what was hit, the cell the water comes to
    /// lie in, and how far along the way it is.
    hit: Option<(Hit, IVec3)>,
    max: f32,
}

/// A water impact in the frame of the surface it reached.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hit {
    pub body: u64,
    pub cell: IVec3,
}

impl Flight {
    /// Outside the coordinate range of a water cell. A source or drain
    /// fits in the existing flight layout in checkpoints and replays.
    pub const EXTERNAL: IVec3 = IVec3::MIN;

    fn sweep(cells: &mut Cells, start: Vec3, end: Vec3, water: bool) -> Option<crate::raycast::Hit> {
        let lo = floor(start.min(end));
        let hi = floor(start.max(end));
        // Most of a fall is through open air.
        if cells.empty(lo, hi) {
            return None;
        }
        let hi = hi + IVec3::ONE;
        let steps = (hi - lo).element_sum() as u32 + 1;
        crate::raycast::raycast_through(|p| cells.material(p), lo, hi, start, end - start, steps, |m| blocks_ray(m) || (water && m == WATER))
            .hit()
            .filter(|h| h.t <= 1.)
    }

    fn destination(hit: crate::raycast::Hit) -> IVec3 {
        wcell(if hit.material == WATER { hit.cell } else { hit.cell + hit.normal })
    }

    // An estimate for streaming and stand-alone fluid users. If the scene
    // changes in flight, the simulation verifies it at the time of contact.
    fn forecast(&mut self, world: &World, tick: u64) {
        (self.land, self.to) = self.path_end(&mut Cells::new(world), tick);
    }

    /// The tick and the water cell this lands at if nothing changes.
    fn path_end(&self, cells: &mut Cells, tick: u64) -> (u64, IVec3) {
        let last = self.launch + 3 * u64::from(crate::sim::TICK_HZ);
        let gravity = Vec3::NEG_Y * (crate::physics::GRAVITY_MS2 / crate::VOXEL_M);
        let mut prev = self.sample(tick).0;
        for step in tick + 1..=last {
            let t = (step - self.launch) as f32 * crate::sim::DT as f32;
            let next = self.from + self.vel * t + gravity * (0.5 * t * t);
            if let Some(hit) = Self::sweep(cells, prev, next, true) {
                return (step, Self::destination(hit));
            }
            if next.y < prev.y && next.y < self.from.y && !cells.world().is_loaded(next.floor().as_ivec3()) {
                return (step, Flight::EXTERNAL);
            }
            prev = next;
        }
        (last, Flight::EXTERNAL)
    }

    /// [`Self::forecast`] of `flights`, several at a time: the path of one
    /// does not depend on another.
    fn forecast_all(mut flights: Vec<&mut Flight>, world: &World, tick: u64) {
        let run = |part: &mut [&mut Flight]| {
            let mut cells = Cells::new(world);
            for f in part {
                (f.land, f.to) = f.path_end(&mut cells, tick);
            }
        };
        if flights.len() < 2 * PATHS_PER_PART {
            return run(&mut flights);
        }
        use rayon::prelude::*;
        crate::gen::tick_workers().install(|| flights.par_chunks_mut(PATHS_PER_PART).for_each(run));
    }

    /// World position and velocity on the swept arc, in voxels and voxels/s.
    pub(crate) fn sample(&self, tick: u64) -> (Vec3, Vec3) {
        let t = tick.saturating_sub(self.launch) as f32 * crate::sim::DT as f32;
        let g = crate::physics::GRAVITY_MS2 / crate::VOXEL_M;
        (self.from + self.vel * t - Vec3::Y * (0.5 * g * t * t), self.vel - Vec3::Y * (g * t))
    }
}

/// Water units per cubic metre (a full 20 cm cell holds 0.008 m³).
pub const UNITS_PER_M3: f32 = FULL as f32 / 0.008;
/// Water meeting a body: the share of its speed along the face it
/// keeps, of its speed into the face it comes back with, and of that speed
/// it spreads sideways with at most.
const SLIDE: f32 = 0.9;
const REBOUND: f32 = 0.08;
const SPLAT: f32 = 0.3;
/// Water slower than this over an upward face stays on it, m/s.
const SETTLE_MS: f32 = 0.8;
/// The least speed water runs over a body at that it cannot lie on, m/s.
const RUNOFF_MS: f32 = 0.3;
/// Water going into water faster than this throws a quarter of itself up
/// again, at this share of its speed.
const CROWN_MS: f32 = 2.5;
const CROWN: f32 = 0.25;

/// Sideways over a face with `normal`, for water that met it at `approach`
/// m/s: a direction and a share of [`SPLAT`] of its own for every parcel.
fn fan(normal: Vec3, approach: f32, tick: u64, index: usize, units: u16) -> Vec3 {
    let h = crate::rng::hash2(tick as u32, index as i32, i32::from(units));
    // A direction from two numbers and a square root: sines and cosines
    // differ in their last bit from one machine to the next.
    let (x, y) = ((h & 0xfff) as f32 - 2047.5, ((h >> 12) & 0xfff) as f32 - 2047.5);
    let turn = glam::Vec2::new(x, y) / (x * x + y * y).sqrt();
    let side = normal.any_orthonormal_vector();
    (side * turn.x + normal.cross(side) * turn.y) * (approach * SPLAT * (h >> 24) as f32 / 255.0)
}

/// Directions one splash tick throws water in.
const SPLASH_JETS: usize = 8;

pub struct Water {
    pub(crate) chunks: chunks::Chunks,
    pub(crate) active: BTreeSet<(i32, i32, i32)>,
    pub(crate) render_dirty: BTreeSet<(i32, i32, i32)>,
    /// Current total (units). Invariant: total = initial + sources − sinks.
    pub total: i64,
    pub initial: i64,
    pub sources: i64,
    pub sinks: i64,
    pub stats: WaterStats,
    /// Net flux of the last step per water cell (units, half of every face
    /// transfer to each side). Derived data for body drag, not state.
    pub(crate) flow: crate::fasthash::FastMap<IVec3, IVec3>,
    /// Persistent sideways flux per face (state): key (cell, axis 0 = +x,
    /// 1 = +z), value in 1/[`FLUX_ONE`] units per step, positive = towards +axis.
    /// Sorted by key; only non-zero entries.
    pub(crate) pipes: Vec<((i32, i32, i32, u8), i32)>,
    /// Bumped on every volume change (derived, not state).
    pub(crate) rev: u64,
    /// Splashed water in the air, in launch order. Invariant with it:
    /// total + airborne() = initial + sources − sinks.
    pub flights: Vec<Flight>,
    /// What each loose body stands in the way of (derived from the bodies,
    /// see [`Water::obstruct`]), and how many bodies shut each 10 cm sub-cell.
    obstacles: crate::fasthash::FastMap<u64, Obstacle>,
    shut: crate::fasthash::FastMap<IVec3, u16>,
    /// The bodies have been looked at since this water was made or loaded.
    obstructed: bool,
    passages: crate::fasthash::FastMap<IVec3, Passage>,
    pub(crate) down: crate::fasthash::FastMap<IVec3, u16>,
    pub(crate) impacts: crate::fasthash::FastMap<u64, cascade::Impact>,
    /// Momentum lost at a landing surface or breaking wave in the latest solve,
    /// in volume units scaled by a 3 m/s fall. Derived, for surface foam.
    pub(crate) landings: crate::fasthash::FastMap<IVec3, i32>,
    /// Recent deposits into water, for ripples between rendered frames.
    pub(crate) arrivals: VecDeque<(u64, IVec3, u16)>,
    /// The tick of the simulation this water belongs to.
    pub(crate) now: u64,
}

/// The 10 cm sub-cells a loose body fills at a pose.
struct Obstacle {
    pos: Vec3,
    rot: glam::Quat,
    revision: u64,
    /// Centres of the 10 cm blocks it fills at least half of (local cells).
    blocks: Vec<Vec3>,
    /// Sorted, unique.
    shut: Vec<(i32, i32, i32)>,
}

/// Water speed per unit of [`Water::flow`]: one unit through a 20 cm face in
/// one 30 Hz step is (1/512 · 0.008 m³) / 0.04 m² · 30 /s.
pub(crate) const FLOW_MS_PER_UNIT: f32 = 0.2 * 30.0 / FULL as f32;

impl Default for Water {
    fn default() -> Self {
        Self::new()
    }
}

/// The water cells of world chunk `c`, from `lo` up to `hi` (exclusive): a
/// chunk holds whole water cells.
fn chunk_wcells(c: IVec3) -> (IVec3, IVec3) {
    let lo = wcell(c * CHUNK);
    (lo, lo + IVec3::splat(CHUNK / SIDE))
}

/// The water the generator left in chunk `c` (its WATER cells), as volumes
/// added to water cells: the share of a sub-cell's open cells that are
/// water. A partially filled cell is already a measured volume, even
/// before the solver first wakes it.
///
/// A sub-cell that is partly ground holds as much as an open one (see
/// [`Water::geo`]). Under water it is full: counted by the cells the ground
/// leaves it, the bed of every lake came in short of water, and the lake
/// ran into its own bed as soon as anything woke it.
fn seed_volume(c: IVec3, ch: &Chunk, mut add: impl FnMut(IVec3, u16)) {
    if ch.is_collapsed() && !matches!(ch.brick(0), Brick::Uniform(WATER)) {
        return;
    }
    for (bi, b) in ch.bricks().enumerate() {
        let units = match b {
            Brick::Empty => continue,
            Brick::Uniform(m) if *m != WATER => continue,
            Brick::Uniform(_) => UNIT,
            Brick::Packed(pb) if !pb.may_contain(WATER) => continue,
            _ => {
                let open = openings(Some(b)).0;
                let water = (0..SUB_CELLS as usize).filter(|&i| b.get(i) == WATER).count() as i32;
                if water == 0 || 2 * open < SUB_CELLS {
                    continue;
                }
                ((water * i32::from(UNIT) + open / 2) / open) as u16
            }
        };
        if units > 0 {
            let bi = bi as i32;
            let s = c * (CHUNK / BRICK) + IVec3::new(bi % 4, (bi / 4) % 4, bi / 16);
            add(s.div_euclid(IVec3::splat(2)), units);
        }
    }
}

/// Is solid cell `p` open to water (loaded and not a ray-blocking material)?
fn open_cell(world: &World, p: IVec3) -> bool {
    world.is_loaded(p) && !blocks_ray(world.material(p))
}

/// The open cells of a sub-cell, and by axis which of its slices have an
/// opening.
fn openings(sub: Option<&Brick>) -> (i32, [u16; 3]) {
    const FULL_SLICES: u16 = (1 << RES) - 1;
    match sub {
        None => (0, [0; 3]),
        Some(Brick::Uniform(m)) if blocks_ray(*m) => (0, [0; 3]),
        Some(Brick::Empty | Brick::Uniform(_)) => (SUB_CELLS, [FULL_SLICES; 3]),
        Some(b) => {
            let mut count = 0;
            let mut mask = [0; 3];
            for (z, slice) in b.solid_bits().into_iter().enumerate() {
                let open = !slice;
                if open == 0 {
                    continue;
                }
                count += open.count_ones() as i32;
                mask[2] |= 1 << z;
                for y in 0..RES {
                    let row = (open >> (RES * y)) as u8;
                    mask[0] |= u16::from(row);
                    mask[1] |= u16::from(row != 0) << y;
                }
            }
            (count, mask)
        }
    }
}

/// A water cell has a single pressure. A complete solid slice, even a
/// single fine voxel thick, partitions it. Keep the widest contiguous
/// opening on each axis, closing the faces across the partition. Use the
/// same limits for writes so the far side of a thin wall stays dry.
#[derive(Clone, Copy)]
struct Passage {
    lo: IVec3,
    hi: IVec3,
}
impl Passage {
    fn new(w: IVec3, mut masks: [u16; 3]) -> Option<Self> {
        let n = SIDE;
        let mut lo = IVec3::ZERO;
        let mut hi = IVec3::splat(n);
        let full = ((1u32 << n) - 1) as u16;
        for (axis, mask) in masks.iter_mut().enumerate() {
            if *mask == full || *mask == 0 {
                continue;
            }
            let mut span = 0;
            while *mask != 0 {
                let first = mask.trailing_zeros() as i32;
                let width = (*mask >> first).trailing_ones() as i32;
                if width > span {
                    span = width;
                    lo[axis] = first;
                    hi[axis] = first + width;
                }
                *mask &= !((((1u32 << width) - 1) << first) as u16);
            }
        }
        (lo != IVec3::ZERO || hi != IVec3::splat(n)).then_some(Self { lo: lo + w * n, hi: hi + w * n })
    }
    fn contains(self, p: IVec3) -> bool {
        p.cmpge(self.lo).all() && p.cmplt(self.hi).all()
    }
}
/// Is sub-cell `s` open to water: are most of its cells?
fn open(world: &World, s: IVec3) -> bool {
    2 * openings(world.brick(s)).0 >= SUB_CELLS
}

/// Muzzle speed of a [`Water::spray`] jet, metres per second.
pub const SPRAY_SPEED: f32 = 8.0;
/// A parcel can cross one 20 cm cell per 30 Hz step, in mm/s.
pub(crate) const MAX_FALL_SPEED: u16 = 6000;

/// Launch direction for the lower ballistic arc from `from` to `to`
/// (both in world voxels). An unreachable or coincident target has no
/// solution. Water still collides with anything in the way.
pub fn spray_direction(from: Vec3, to: Vec3) -> Option<Vec3> {
    let delta = (to - from) * crate::VOXEL_M;
    let g = crate::physics::GRAVITY_MS2;
    let b = SPRAY_SPEED * SPRAY_SPEED - g * delta.y;
    let d2 = delta.length_squared();
    let disc = b * b - g * g * d2;
    if !(d2 > 0. && b > 0. && disc >= 0.) {
        return None;
    }
    // Rationalise the smaller root in t² for targets near the nozzle.
    let time2 = 2. * d2 / (b + disc.sqrt());
    if time2 > (3.0f32).powi(2) {
        return None;
    }
    (delta + Vec3::Y * (0.5 * g * time2)).try_normalize()
}

/// Find the first open water sub-cell against a picked face. On fine
/// grids the first empty voxel can still belong to a mostly solid floor.
/// Never skip across a thin wall or reach beyond one 10 cm sub-cell.
pub fn pump_outlet(world: &World, cell: IVec3, normal: IVec3) -> Option<IVec3> {
    for i in 1..=RES {
        let p = cell + normal * i;
        if !open_cell(world, p) {
            return None;
        }
        if open(world, p.div_euclid(IVec3::splat(RES))) {
            return Some(p);
        }
    }
    None
}

/// Display writes that leave no water in the few open cells of the mostly
/// solid sub-cell `s`.
fn sub_dry(world: &World, s: IVec3, out: &mut Vec<(IVec3, MaterialId)>) {
    match world.brick(s) {
        None | Some(Brick::Empty) => {}
        Some(Brick::Uniform(m)) if *m != WATER => {}
        Some(b) => out.extend(sub_cells(s).enumerate().filter(|&(i, _)| b.get(i) == WATER).map(|(_, p)| (p, AIR))),
    }
}

/// Display writes for open sub-cell `s`, filled up to `rows` cells over
/// each of its columns (x, z): WATER below, AIR above and outside `cut`.
fn sub_rows(world: &World, s: IVec3, rows: impl Fn(i32, i32) -> i32, cut: Option<Passage>, out: &mut Vec<(IVec3, MaterialId)>) {
    let (mut none, mut full) = (true, true);
    for (z, x) in (0..RES).flat_map(|z| (0..RES).map(move |x| (z, x))) {
        none &= rows(x, z) == 0;
        full &= rows(x, z) == RES;
    }
    match world.brick(s) {
        None => {}
        Some(Brick::Empty) if none => {}
        Some(Brick::Uniform(m)) if blocks_ray(*m) => {}
        Some(Brick::Uniform(m)) if *m == WATER && full && cut.is_none() => {}
        Some(b) => {
            for (i, p) in sub_cells(s).enumerate() {
                let m = b.get(i);
                let l = p - s * RES;
                let want = if l.y >= rows(l.x, l.z) || cut.is_some_and(|c| !c.contains(p)) { AIR } else { WATER };
                if !blocks_ray(m) && m != want {
                    out.push((p, want));
                }
            }
        }
    }
}

/// The solid cells of sub-cell `s`, in the order of its brick.
fn sub_cells(s: IVec3) -> impl Iterator<Item = IVec3> {
    (0..SUB_CELLS).map(move |i| s * RES + IVec3::new(i % RES, (i / RES) % RES, i / (RES * RES)))
}

fn sub(i: usize) -> IVec3 {
    IVec3::new((i & 1) as i32, ((i >> 1) & 1) as i32, (i >> 2) as i32)
}

/// `set` with the cells of `sorted` (in order, each once) in it as well.
fn union(set: BTreeSet<(i32, i32, i32)>, sorted: Vec<(i32, i32, i32)>) -> BTreeSet<(i32, i32, i32)> {
    if set.is_empty() {
        return sorted.into_iter().collect();
    }
    let mut all: Vec<(i32, i32, i32)> = set.into_iter().collect();
    all.extend(sorted);
    // (two runs in order: a merge)
    all.sort();
    all.dedup();
    all.into_iter().collect()
}

/// Cells shown anew in a piece of work, at least (see [`Water::render_writes`]).
const STILL_PER_PART: usize = 64;

/// What one cell is to write into the world.
enum Piece {
    /// Worked out already (water on its way down).
    Ready(Vec<(IVec3, MaterialId)>),
    /// Water at rest or spreading, with the passage through the cell.
    Still { w: IVec3, still: show::Still, cut: Option<Passage> },
}

/// The writes that make water cell `w` show water at rest.
fn still_writes(world: &World, w: IVec3, still: show::Still, cut: Option<Passage>, writes: &mut Vec<(IVec3, MaterialId)>) {
    let rows = still.rows();
    for k in 0..8 {
        let s = w * 2 + sub(k);
        if open(world, s) {
            let o = sub(k) * RES;
            sub_rows(world, s, |x, z| rows(o.y > 0, o.x + x, o.z + z), cut, writes);
        } else {
            sub_dry(world, s, writes);
        }
    }
}

/// The water cells `runs` lie in, in order, and whether one of them has to
/// do with water there.
fn touched_cells<'a>(runs: impl Iterator<Item = &'a CellRun>) -> Vec<((i32, i32, i32), bool)> {
    // Each run touches a range of water cells along x: collect those ranges
    // (y, z, first x, last x, water), merge equal ones (the cell rows of one
    // water row mostly give the same range), then expand and merge again.
    let mut ranges: Vec<(i32, i32, i32, i32, bool)> = runs
        .map(|run| {
            let (a, b) = (wcell(run.start), wcell(run.end() - IVec3::X));
            (a.y, a.z, a.x, b.x, run.old == WATER || run.new == WATER)
        })
        .collect();
    ranges.sort_unstable();
    ranges.dedup_by(|b, a| {
        let same = (a.0, a.1, a.2, a.3) == (b.0, b.1, b.2, b.3);
        a.4 |= same && b.4;
        same
    });
    let mut cells: Vec<_> = ranges.into_iter().flat_map(|(y, z, x0, x1, wet)| (x0..=x1).map(move |x| ((x, y, z), wet))).collect();
    cells.sort_unstable();
    cells.dedup_by(|b, a| {
        a.1 |= a.0 == b.0 && b.1;
        a.0 == b.0
    });
    cells
}

impl Water {
    pub fn new() -> Self {
        Self {
            chunks: Default::default(),
            active: BTreeSet::new(),
            render_dirty: BTreeSet::new(),
            total: 0,
            initial: 0,
            sources: 0,
            sinks: 0,
            flow: Default::default(),
            pipes: Vec::new(),
            rev: 0,
            stats: WaterStats::default(),
            flights: Vec::new(),
            obstacles: Default::default(),
            shut: Default::default(),
            obstructed: false,
            passages: Default::default(),
            down: Default::default(),
            impacts: Default::default(),
            landings: Default::default(),
            arrivals: VecDeque::new(),
            now: 0,
        }
    }

    /// Take over the WATER cells the generator wrote (asleep: already at rest).
    pub fn from_world(world: &World) -> Self {
        let t = std::time::Instant::now();
        let mut wt = Self::new();
        let mut coords: Vec<IVec3> = world.chunk_coords().copied().collect();
        coords.sort_by_key(|c| (c.x, c.y, c.z));
        for c in coords {
            wt.total += wt.seed_chunk(c, world.chunk(c).unwrap());
        }
        wt.initial = wt.total;
        wt.stats.init_us = t.elapsed().as_micros() as u64;
        wt
    }

    /// Take over the WATER cells of chunk `c` (at rest, as the generator left
    /// them). Returns the units added; the caller books them.
    fn seed_chunk(&mut self, c: IVec3, ch: &Chunk) -> i64 {
        let mut added = 0;
        seed_volume(c, ch, |w, a| {
            self.set_vol(w, self.vol(w) + a);
            added += i64::from(a);
        });
        added
    }

    /// Chunk `c` was loaded into the world (see [`crate::stream`]): its
    /// water comes in at rest when `seed` (otherwise it is already here, from
    /// a save), and the water next to it sees its cells instead of a wall.
    pub(crate) fn on_chunk_loaded(&mut self, c: IVec3, ch: &Chunk, seed: bool) {
        if seed {
            let added = self.seed_chunk(c, ch);
            self.total += added;
            self.initial += added;
        }
        self.refresh_around(c);
    }

    /// Chunk `c` (holding `ch`, as generated) is about to leave the world:
    /// is its water still exactly what [`Water::on_chunk_loaded`] put there?
    pub(crate) fn chunk_untouched(&self, c: IVec3, ch: &Chunk) -> bool {
        let mut seeded: BTreeMap<(i32, i32, i32), u16> = BTreeMap::new();
        seed_volume(c, ch, |w, a| *seeded.entry(key(w)).or_insert(0) += a);
        let (lo, hi) = chunk_wcells(c);
        // most land holds no water and none came: its water chunk is dry
        // (a chunk's water cells lie in one water chunk)
        let dry = self.chunks.get(&Self::chunk_of(lo).0).is_none_or(|w| w.wet == 0);
        if seeded.is_empty() && dry {
            return !self.flights.iter().any(|f| f.to.cmpge(lo).all() && f.to.cmplt(hi).all());
        }
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    if self.vol(IVec3::new(x, y, z)) != seeded.get(&(x, y, z)).copied().unwrap_or(0) {
                        return false;
                    }
                }
            }
        }
        // nothing in flight lands here
        !self.flights.iter().any(|f| f.to.cmpge(lo).all() && f.to.cmplt(hi).all())
    }

    /// Chunk `c` left the world: its water goes with it (booked out of the
    /// initial volume, as loading booked it in).
    pub(crate) fn on_chunk_unloaded(&mut self, c: IVec3) {
        let (lo, hi) = chunk_wcells(c);
        if !self.near_water(lo - IVec3::ONE, hi) {
            return; // no water and nothing known about it here
        }
        let mut removed = 0i64;
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let w = IVec3::new(x, y, z);
                    let v = self.vol(w);
                    if v > 0 {
                        self.set_vol(w, 0);
                        removed += v as i64;
                    }
                    self.active.remove(&key(w));
                    self.render_dirty.remove(&key(w));
                    self.flow.remove(&w);
                    self.down.remove(&w);
                    self.passages.remove(&w);
                }
            }
        }
        let inside = |x: i32, y: i32, z: i32| x >= lo.x && x < hi.x && y >= lo.y && y < hi.y && z >= lo.z && z < hi.z;
        self.pipes.retain(|&((x, y, z, _), _)| !inside(x, y, z));
        self.total -= removed;
        self.initial -= removed;
        self.refresh_around(c);
    }

    /// Forget the cached geometry of the water cells in and around chunk `c`
    /// and wake the water next to it.
    fn refresh_around(&mut self, c: IVec3) {
        let (lo, hi) = chunk_wcells(c);
        if !self.near_water(lo - IVec3::ONE, hi) {
            return;
        }
        for z in lo.z - 1..=hi.z {
            for y in lo.y - 1..=hi.y {
                for x in lo.x - 1..=hi.x {
                    let w = IVec3::new(x, y, z);
                    self.invalidate(w);
                    let edge = x < lo.x || x >= hi.x || y < lo.y || y >= hi.y || z < lo.z || z >= hi.z;
                    if edge && self.vol(w) > 0 {
                        self.active.insert(key(w));
                    }
                }
            }
        }
    }

    /// The chunk of a cell and its index there. Every look at a cell
    /// starts here: shifts and masks, which for a power of two are the
    /// same as the euclidean quotient and remainder.
    #[inline]
    fn chunk_of(w: IVec3) -> (IVec3, usize) {
        const SHIFT: u32 = WC.trailing_zeros();
        const _: () = assert!(WC == 1 << SHIFT);
        let c = IVec3::new(w.x >> SHIFT, w.y >> SHIFT, w.z >> SHIFT);
        let l = IVec3::new(w.x & (WC - 1), w.y & (WC - 1), w.z & (WC - 1));
        (c, (l.x + l.y * WC + l.z * WC * WC) as usize)
    }

    #[inline]
    pub fn vol(&self, w: IVec3) -> u16 {
        let (c, i) = Self::chunk_of(w);
        self.chunks.get(&c).map_or(0, |ch| ch.vol[i])
    }

    /// Water cells that moved in the last step and how fast (m/s, net
    /// flow), in no particular order. For sounds and effects; not state.
    pub fn flowing(&self) -> impl Iterator<Item = (IVec3, Vec3)> + '_ {
        self.flow.iter().filter(|(_, f)| **f != IVec3::ZERO).map(|(w, f)| (*w, f.as_vec3() * FLOW_MS_PER_UNIT))
    }

    fn set_vol(&mut self, w: IVec3, v: u16) {
        let (c, i) = Self::chunk_of(w);
        self.rev += 1;
        let ch = self.chunks.get_or_new(c);
        match (ch.vol[i] == 0, v == 0) {
            (true, false) => ch.wet += 1,
            (false, true) => ch.wet -= 1,
            _ => {}
        }
        if v == 0 {
            self.down.remove(&w);
        } else if v > ch.vol[i] {
            // Incoming water at rest dilutes the carried momentum. Face
            // transfers set the mixed velocity after both volumes commit.
            if let Some(speed) = self.down.get_mut(&w) {
                *speed = (u32::from(*speed) * u32::from(ch.vol[i]) / u32::from(v)).max(1) as u16;
            }
        }
        ch.vol[i] = v;
        ch.rev = self.rev;
    }

    #[inline]
    fn geo(&mut self, world: &World, w: IVec3) -> Geo {
        let (c, i) = Self::chunk_of(w);
        if let Some(ch) = self.chunks.get(&c) {
            if ch.geo[i] != UNKNOWN {
                return Geo::unpack(ch.geo[i]);
            }
        }
        self.work_out_geo(world, w)
    }

    /// The geometry of a cell not looked at since the ground there changed.
    #[inline(never)]
    fn work_out_geo(&mut self, world: &World, w: IVec3) -> Geo {
        let (c, i) = Self::chunk_of(w);
        let base = w * 2;
        let mut g = Geo { lo: 0, hi: 0, partial: false, face: [0; 3] };
        let mut masks = [0; 3];
        for k in 0..8 {
            let offset = sub(k);
            let (n, slices) = openings(world.brick(base + offset));
            g.partial |= n < SUB_CELLS;
            for axis in 0..3 {
                masks[axis] |= slices[axis] << (offset[axis] * RES);
            }
            if n * 2 >= SUB_CELLS {
                if k & 2 == 0 {
                    g.lo += 1;
                } else {
                    g.hi += 1;
                }
            }
        }
        if let Some(cut) = Passage::new(w, masks) {
            self.passages.insert(w, cut);
        } else {
            self.passages.remove(&w);
        }
        for (axis, f) in g.face.iter_mut().enumerate() {
            let mut free = 0;
            for a in 0..2 {
                for b in 0..2 {
                    let mut inner = IVec3::ZERO;
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    inner[axis] = 1;
                    inner[u] = a;
                    inner[v] = b;
                    let mut outer = inner;
                    outer[axis] = 2;
                    if open(world, base + inner) && open(world, base + outer) {
                        free += 1;
                        // The vertical solve sweeps the exact moving faces.
                        // Counting them here as well would debit a blade twice.
                        if axis == 1 || self.shut.is_empty() || !(self.shut.contains_key(&(base + inner)) || self.shut.contains_key(&(base + outer))) {
                            *f += 1;
                        }
                    }
                }
            }
            // a body in the way narrows the face, it never seals it: the
            // water it stands in stays connected to the water around it
            if free > 0 {
                *f = (*f).max(1);
            }
        }
        self.chunks.get_or_new(c).geo[i] = g.pack();
        g
    }

    fn invalidate(&mut self, w: IVec3) {
        self.passages.remove(&w);
        let (c, i) = Self::chunk_of(w);
        if let Some(ch) = self.chunks.get_mut(&c) {
            ch.geo[i] = UNKNOWN;
            ch.shown[i] = UNSHOWN;
        }
    }

    /// Open area (0..4) of the face of `w` towards neighbour `w + d`.
    #[inline]
    fn face(&mut self, world: &World, w: IVec3, d: IVec3) -> u16 {
        let axis = if d.x != 0 {
            0
        } else if d.y != 0 {
            1
        } else {
            2
        };
        let (a, b) = if d[axis] > 0 { (w, w + d) } else { (w + d, w) };
        let ga = self.geo(world, a);
        let open = ga.face[axis];
        if open > 0 {
            // (a cell with no ground in it has no passage)
            let gb = self.geo(world, b);
            let face = b[axis] * SIDE;
            if (ga.partial && self.passages.get(&a).is_some_and(|c| c.hi[axis] < face))
                || (gb.partial && self.passages.get(&b).is_some_and(|c| c.lo[axis] > face))
            {
                return 0;
            }
        }
        open
    }

    pub fn cap(&mut self, world: &World, w: IVec3) -> u16 {
        self.geo(world, w).cap()
    }

    /// Water around the box of solid cells `[lo, hi]`, at water-chunk (6.4 m)
    /// granularity: does any chunk hold water, and the latest change revision.
    pub fn region(&self, lo: Vec3, hi: Vec3) -> (bool, u64) {
        let cell = SIDE as f32;
        let c0 = (lo / cell).floor().as_ivec3().div_euclid(IVec3::splat(WC)) - IVec3::ONE;
        let c1 = (hi / cell).floor().as_ivec3().div_euclid(IVec3::splat(WC)) + IVec3::ONE;
        let (mut wet, mut rev) = (false, 0);
        for z in c0.z..=c1.z {
            for y in c0.y..=c1.y {
                for x in c0.x..=c1.x {
                    if let Some(ch) = self.chunks.get(&IVec3::new(x, y, z)) {
                        wet |= ch.wet > 0;
                        rev = rev.max(ch.rev);
                    }
                }
            }
        }
        (wet, rev)
    }

    /// Loose bodies stand in the way of the water: a face of a
    /// water cell loses the quarters a body fills, down to one, so water
    /// backs up behind a log across a stream and runs on past it. The volume
    /// a cell holds does not change. A pure function of the poses, so a
    /// loaded world shuts the same faces as the one that was saved.
    ///
    /// Call it at the end of a tick. Water cells next to a face that
    /// changed wake up, except on the first call after this water was made
    /// or loaded: that one only finds again what the bodies already shut
    /// (see [`Self::obstruct_first`]).
    pub fn obstruct(&mut self, bodies: &[crate::body::VoxelBody]) {
        self.obstruct_waking(bodies, self.obstructed);
        self.obstructed = true;
    }

    /// At the start of a tick: the faces the bodies shut when the water was
    /// saved, found again without waking anything (the saved water already
    /// holds what was awake).
    pub fn obstruct_first(&mut self, bodies: &[crate::body::VoxelBody]) {
        if !self.obstructed {
            self.obstruct(bodies);
        }
    }

    fn obstruct_waking(&mut self, bodies: &[crate::body::VoxelBody], wake: bool) {
        let gone: Vec<u64> = self.obstacles.keys().copied().filter(|id| bodies.binary_search_by_key(id, |b| b.id).is_err()).collect();
        for id in gone {
            let old = self.obstacles.remove(&id).unwrap();
            self.reshut(&old.shut, &[], wake);
        }
        for b in bodies {
            let (lo, hi) = b.world_aabb();
            if !self.region(lo, hi).0 {
                if let Some(old) = self.obstacles.remove(&b.id) {
                    self.reshut(&old.shut, &[], wake);
                }
                continue;
            }
            let known = self.obstacles.get(&b.id);
            if known.is_some_and(|o| o.pos == b.pos && o.rot == b.rot && o.revision == b.revision) {
                continue;
            }
            let blocks = match self.obstacles.remove(&b.id) {
                Some(o) if o.revision == b.revision => {
                    self.obstacles.insert(b.id, Obstacle { shut: o.shut, blocks: vec![], ..o });
                    o.blocks
                }
                other => {
                    if let Some(o) = other {
                        self.obstacles.insert(b.id, Obstacle { blocks: vec![], ..o });
                    }
                    let mut bins: BTreeMap<(i32, i32, i32), i32> = BTreeMap::new();
                    for (cell, _) in b.solid_cells() {
                        *bins.entry(key(cell.div_euclid(IVec3::splat(RES)))).or_default() += 1;
                    }
                    bins.into_iter().filter(|&(_, n)| 2 * n >= SUB_CELLS).map(|((x, y, z), _)| (IVec3::new(x, y, z).as_vec3() + 0.5) * RES as f32).collect()
                }
            };
            // eight points per block: a turned body leaves no gaps
            let q = 0.25 * RES as f32;
            let mut shut: Vec<u64> = Vec::with_capacity(blocks.len() * 8);
            for &c in &blocks {
                for k in 0..8 {
                    let o = (sub(k).as_vec3() * 2.0 - 1.0) * q;
                    // (packed keys sort as the cells do, only faster)
                    shut.push(pk(floor(b.to_world(c + o) / RES as f32), 0));
                }
            }
            shut.sort_unstable();
            shut.dedup();
            let shut: Vec<(i32, i32, i32)> = shut.into_iter().map(|k| key(unpk(k).0)).collect();
            let old = self.obstacles.remove(&b.id).map(|o| o.shut).unwrap_or_default();
            self.reshut(&old, &shut, wake);
            self.obstacles.insert(b.id, Obstacle { pos: b.pos, rot: b.rot, revision: b.revision, blocks, shut });
        }
    }

    /// A body left the sub-cells `old` and fills `new` (both sorted).
    fn reshut(&mut self, old: &[(i32, i32, i32)], new: &[(i32, i32, i32)], wake: bool) {
        let (mut i, mut j) = (0, 0);
        let mut touched = vec![];
        while i < old.len() || j < new.len() {
            let leave = j == new.len() || (i < old.len() && old[i] < new[j]);
            let enter = i == old.len() || (j < new.len() && new[j] < old[i]);
            if leave {
                let s = IVec3::new(old[i].0, old[i].1, old[i].2);
                let n = self.shut.get_mut(&s).expect("a sub-cell a body filled");
                *n -= 1;
                if *n == 0 {
                    self.shut.remove(&s);
                    touched.push(s);
                }
                i += 1;
            } else if enter {
                let s = IVec3::new(new[j].0, new[j].1, new[j].2);
                let n = self.shut.entry(s).or_default();
                *n += 1;
                if *n == 1 {
                    touched.push(s);
                }
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
        for s in touched {
            // the faces of its cell, and the + faces of the cells before it
            let w = s.div_euclid(IVec3::splat(2));
            for m in [w, w - IVec3::X, w - IVec3::Y, w - IVec3::Z] {
                let (c, i) = Self::chunk_of(m);
                if let Some(ch) = self.chunks.get_mut(&c) {
                    ch.geo[i] = UNKNOWN;
                }
            }
            if wake {
                self.wake(w);
            }
        }
    }

    /// Height of the water surface over cell `w` (water cells), through the
    /// full cells above it; `None` where `w` is dry.
    fn surface(&mut self, world: &World, w: IVec3) -> Option<f32> {
        if self.vol(w) == 0 {
            return None;
        }
        let mut top = w;
        for _ in 0..64 {
            let up = top + IVec3::Y;
            if self.vol(top) >= self.cap(world, top) && self.vol(up) > 0 && !self.down.contains_key(&up) && self.face(world, top, IVec3::Y) > 0 {
                top = up;
            } else {
                break;
            }
        }
        Some(top.y as f32 + self.fill_height(world, top))
    }

    /// How much deeper the water stands on the −x / −z side of the point `p`
    /// (solid cells) than on the + side, in metres of head: what pushes a
    /// body that holds water back, or that a surge reaches. Zero inside
    /// level water and against a wall.
    pub(crate) fn head_drop(&mut self, world: &World, p: Vec3, memo: &mut crate::fasthash::FastMap<IVec3, f32>) -> Vec3 {
        let cell = SIDE as f32;
        let q = p / cell;
        let mut out = Vec3::ZERO;
        for axis in [0, 2] {
            let mut half = Vec3::ZERO;
            half[axis] = 0.5;
            let (a, b) = ((q - half).floor().as_ivec3(), (q + half).floor().as_ivec3());
            if a == b {
                continue;
            }
            let (ha, hb) = (Self::head_at(self, world, a, q.y, memo), Self::head_at(self, world, b, q.y, memo));
            if let (Some(ha), Some(hb)) = (ha, hb) {
                out[axis] = (ha - hb) * 0.2;
            }
        }
        out
    }

    /// Depth of point height `y` (water cells) under the surface over `w`;
    /// `None` where `w` is solid. `memo` holds the surfaces found so far
    /// (−1 solid, −2 dry).
    fn head_at(&mut self, world: &World, w: IVec3, y: f32, memo: &mut crate::fasthash::FastMap<IVec3, f32>) -> Option<f32> {
        let s = match memo.get(&w) {
            Some(&s) => s,
            None => {
                let s = if self.cap(world, w) == 0 || self.down.contains_key(&w) { -1.0 } else { self.surface(world, w).unwrap_or(-2.0) };
                memo.insert(w, s);
                s
            }
        };
        if s == -1.0 {
            None
        } else if s == -2.0 {
            Some(0.0)
        } else {
            Some((s - y).max(0.0))
        }
    }

    /// The speed the water itself moves at through solid-cell point `p`,
    /// m/s (zero where dry): the part of the cell's water that went on in
    /// the last step, times a cell per step. A thin sheet coming down a
    /// fall is as fast as a full cell of it.
    pub fn current(&self, p: Vec3) -> Vec3 {
        let w = (p / (SIDE as f32)).floor().as_ivec3();
        let v = self.vol(w);
        if v == 0 {
            return Vec3::ZERO;
        }
        if let Some(&speed) = self.down.get(&w) {
            return Vec3::NEG_Y * (f32::from(speed) * 0.001);
        }
        let through = self.flow.get(&w).copied().unwrap_or(IVec3::ZERO).as_vec3() * 0.5;
        (through / v.max(UNIT) as f32).clamp_length_max(1.0) * (FLOW_MS_PER_UNIT * FULL as f32)
    }

    /// Water surface height inside cell `w`, in cell heights (0 = dry, 1 = full).
    /// The lower layer fills first, as in [`Self::level`].
    pub(crate) fn fill_height(&mut self, world: &World, w: IVec3) -> f32 {
        let v = self.vol(w);
        if v == 0 {
            return 0.0;
        }
        (self.level(world, w, v) - w.y * LEVEL) as f32 / LEVEL as f32
    }

    /// How much of a sample `height_m` tall centred on `p` (solid-cell
    /// coordinates) is under water: 0 to 1, linear over its height, so that
    /// layers of samples give a volume exactly linear in depth.
    pub fn submerged(&mut self, world: &World, p: Vec3, height_m: f32) -> f32 {
        let cell = SIDE as f32;
        let q = p / cell; // water-cell units
        let w = q.floor().as_ivec3();
        let h = q.y - w.y as f32;
        let mut hw = self.fill_height(world, w);
        if hw >= 1.0 {
            hw += self.fill_height(world, w + IVec3::Y);
        } else if hw <= 0.0 {
            hw = self.fill_height(world, w - IVec3::Y) - 1.0;
        }
        let ramp = height_m / 0.2; // in water-cell heights
        ((hw - h) / ramp + 0.5).clamp(0.0, 1.0)
    }

    fn level(&mut self, world: &World, w: IVec3, v: u16) -> i32 {
        let g = self.geo(world, w);
        let (lo, hi) = (g.lo as i32 * UNIT as i32, g.hi as i32 * UNIT as i32);
        let v = v as i32;
        let half = LEVEL / 2;
        let local = if lo > 0 && v <= lo {
            v * half / lo
        } else if hi > 0 {
            half + (v - lo).max(0) * half / hi
        } else {
            LEVEL
        };
        w.y * LEVEL + local
    }

    /// Mark `w` and its neighbours for the next step. Dry cells are skipped:
    /// a step only ever moves water out of wet cells.
    fn wake(&mut self, w: IVec3) {
        for m in std::iter::once(w).chain(NEIGH.iter().map(|&n| w + n)) {
            if self.vol(m) > 0 {
                self.active.insert(key(m));
            }
        }
    }

    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Water that must leave if `cells` become solid: Σ max(0, v − new capacity).
    fn excess_if_solid(&mut self, world: &World, shape: &EditShape) -> BTreeMap<(i32, i32, i32), u16> {
        let mut closing: BTreeMap<(i32, i32, i32), u16> = BTreeMap::new();
        // a sub-cell closes when the filled cells leave most of it solid;
        // count the open cells the brush fills per sub-cell, a sub-cell's
        // part of a row at a time
        let mut filled: crate::fasthash::FastMap<(i32, i32, i32), i32> = Default::default();
        shape.for_each_row(|y, z, x0, x1| {
            let mut x = x0;
            while x < x1 {
                let end = x1.min((x.div_euclid(RES) + 1) * RES);
                let p = IVec3::new(x, y, z);
                let s = p.div_euclid(IVec3::splat(RES));
                let n = match world.brick(s) {
                    None => 0,
                    Some(Brick::Empty) => end - x,
                    Some(Brick::Uniform(m)) if blocks_ray(*m) => 0,
                    Some(Brick::Uniform(_)) => end - x,
                    Some(b) => {
                        let l = p - s * RES;
                        let i = (l.x + l.y * RES + l.z * RES * RES) as usize;
                        (0..(end - x) as usize).filter(|&k| !blocks_ray(b.get(i + k))).count() as i32
                    }
                };
                if n > 0 {
                    *filled.entry(key(s)).or_insert(0) += n;
                }
                x = end;
            }
        });
        for (&(x, y, z), &f) in &filled {
            let s = IVec3::new(x, y, z);
            let o = openings(world.brick(s)).0;
            if 2 * o >= SUB_CELLS && 2 * (o - f) < SUB_CELLS {
                *closing.entry(key(s.div_euclid(IVec3::splat(2)))).or_insert(0) += 1;
            }
        }
        let mut out = BTreeMap::new();
        for (&(x, y, z), &n) in &closing {
            let w = IVec3::new(x, y, z);
            let v = self.vol(w);
            if v == 0 {
                continue;
            }
            let new_cap = self.cap(world, w).saturating_sub(n * UNIT);
            if v > new_cap {
                out.insert((x, y, z), v - new_cap);
            }
        }
        out
    }

    /// Breadth-first free space reachable from `from` (upward first), skipping
    /// `blocked`. Cells in `through` were just filled by an edit: water pressed
    /// out of them may leave into any neighbour with open space (their own
    /// faces are already closed).
    fn reachable_free(
        &mut self,
        world: &World,
        from: &[IVec3],
        blocked: &BTreeSet<(i32, i32, i32)>,
        through: &BTreeSet<(i32, i32, i32)>,
        need: u64,
    ) -> Vec<(IVec3, u16)> {
        let mut seen: BTreeSet<(i32, i32, i32)> = from.iter().map(|&w| key(w)).collect();
        let mut q: VecDeque<IVec3> = from.iter().copied().collect();
        let mut out = vec![];
        let mut found = 0u64;
        while let Some(w) = q.pop_front() {
            if seen.len() > DISPLACE_BUDGET || found >= need {
                break;
            }
            for n in NEIGH {
                let m = w + n;
                if seen.contains(&key(m)) {
                    continue;
                }
                let pass = if through.contains(&key(w)) { through.contains(&key(m)) || self.cap(world, m) > 0 } else { self.face(world, w, n) > 0 };
                if !pass {
                    continue;
                }
                seen.insert(key(m));
                if blocked.contains(&key(m)) {
                    continue;
                }
                let free = self.cap(world, m).saturating_sub(self.vol(m));
                if free > 0 {
                    out.push((m, free));
                    found += free as u64;
                }
                q.push_back(m);
            }
        }
        out
    }

    /// Pre-check: can these cells become solid without destroying water?
    pub fn can_fill(&mut self, world: &World, shape: &EditShape) -> bool {
        // A dry placement cannot displace any water. Check coarse bounds
        // before counting the open fine cells under every row of a stamp.
        let (lo, hi) = shape.bounds();
        if lo.cmpge(hi).any() || !self.near_water(wcell(lo), wcell(hi - IVec3::ONE)) {
            return true;
        }
        let excess = self.excess_if_solid(world, shape);
        if excess.is_empty() {
            return true;
        }
        let need: u64 = excess.values().map(|&v| v as u64).sum();
        let from: Vec<IVec3> = excess.keys().map(|&(x, y, z)| IVec3::new(x, y, z)).collect();
        // water cells the brush reaches, a row's water-cell range at a time
        let mut blocked: BTreeSet<(i32, i32, i32)> = BTreeSet::new();
        shape.for_each_row(|y, z, x0, x1| {
            let (a, b) = (wcell(IVec3::new(x0, y, z)), wcell(IVec3::new(x1 - 1, y, z)));
            for wx in a.x..=b.x {
                blocked.insert((wx, a.y, a.z));
            }
        });
        let free: u64 = self.reachable_free(world, &from, &blocked, &BTreeSet::new(), need).iter().map(|f| f.1 as u64).sum();
        let ok = free >= need;
        if !ok {
            self.stats.rejected_no_room += 1;
        }
        ok
    }

    /// Does any water chunk (water, or geometry learned for it) reach the
    /// water cells from `lo` to `hi`?
    pub(crate) fn near_water(&self, lo: IVec3, hi: IVec3) -> bool {
        let (c0, c1) = (Self::chunk_of(lo).0, Self::chunk_of(hi).0);
        let n = (c1 - c0 + IVec3::ONE).as_i64vec3().element_product();
        if n <= self.chunks.len() as i64 {
            (c0.z..=c1.z).any(|z| (c0.y..=c1.y).any(|y| (c0.x..=c1.x).any(|x| self.chunks.contains_key(&IVec3::new(x, y, z)))))
        } else {
            self.chunks.keys().any(|c| c.cmpge(c0).all() && c.cmple(c1).all())
        }
    }

    /// React to an accepted world change (edit, undo, detachment): refresh the
    /// geometry, wake the region, displace water out of cells that filled up and
    /// count placed WATER as a source.
    pub fn on_world_change(&mut self, world: &World, cs: &ChangeSet) {
        // (only what turns open cells solid, solid cells open, or is water)
        let matters = |run: &CellRun| run.old == WATER || run.new == WATER || blocks_ray(run.old) != blocks_ray(run.new);
        // Dry land with no water round the change (a felled tree in a forest,
        // of hundreds of thousands of runs): nothing to do.
        let (mut lo, mut hi, mut wet) = (IVec3::MAX, IVec3::MIN, false);
        for run in cs.runs.iter().filter(|r| matters(r)) {
            lo = lo.min(run.start);
            hi = hi.max(run.end() - IVec3::X);
            wet |= run.old == WATER || run.new == WATER;
        }
        if lo.x > hi.x || !(wet || self.near_water(wcell(lo) - IVec3::ONE, wcell(hi) + IVec3::ONE)) {
            return;
        }
        let touched = touched_cells(cs.runs.iter().filter(|r| matters(r)));
        for &((x, y, z), _) in &touched {
            for d in [IVec3::ZERO, IVec3::NEG_X, IVec3::NEG_Y, IVec3::NEG_Z] {
                self.invalidate(IVec3::new(x, y, z) + d);
            }
        }
        self.place(world, cs);
        // wake around the change; redisplay cells that hold or held water
        for &((x, y, z), wet) in &touched {
            let w = IVec3::new(x, y, z);
            self.wake(w);
            if wet || self.vol(w) > 0 {
                self.render_dirty.insert((x, y, z));
            }
        }
        self.press_out(world, touched.into_iter().map(|t| t.0).collect());
    }

    /// Water placed by a command is a source (bounded by a cell's capacity).
    fn place(&mut self, world: &World, cs: &ChangeSet) {
        // (a solid cell is an eighth of a unit: count first and divide once)
        let mut placed: BTreeMap<(i32, i32, i32), u32> = BTreeMap::new();
        for run in cs.runs.iter().filter(|r| r.new == WATER && r.old != WATER) {
            for (p, l) in run.segments(SIDE) {
                *placed.entry(key(wcell(p))).or_insert(0) += (l.x - p.x + 1) as u32;
            }
        }
        for ((x, y, z), n) in placed {
            let w = IVec3::new(x, y, z);
            let v = self.vol(w);
            let a = ((n * UNIT as u32 / SUB_CELLS as u32) as u16).min(self.cap(world, w).saturating_sub(v));
            if a > 0 {
                self.set_vol(w, v + a);
                self.total += a as i64;
                self.sources += a as i64;
            }
        }
    }

    /// The `touched` cells that lost capacity push what they hold too much
    /// into the free space it can reach.
    fn press_out(&mut self, world: &World, touched: BTreeSet<(i32, i32, i32)>) {
        let mut from: Vec<IVec3> = vec![];
        let mut left = 0u64;
        for &(x, y, z) in &touched {
            let w = IVec3::new(x, y, z);
            let v = self.vol(w);
            if v == 0 {
                continue;
            }
            let c = self.cap(world, w);
            if v > c {
                from.push(w);
                left += u64::from(v - c);
                self.set_vol(w, c);
            }
        }
        if left == 0 {
            return;
        }
        for (m, free) in self.reachable_free(world, &from, &BTreeSet::new(), &touched, left) {
            let a = u64::from(free).min(left);
            self.set_vol(m, self.vol(m) + a as u16);
            self.wake(m);
            self.render_dirty.insert(key(m));
            left -= a;
            if left == 0 {
                return;
            }
        }
        self.total -= left as i64;
        self.sinks += left as i64;
        self.stats.displace_lost += left;
    }

    /// One water step. What it moved is shown by the next
    /// [`Water::render_writes`]: the simulation steps on one tick and shows
    /// on the next, so the two halves of the work fall in two frames.
    pub fn step(&mut self, world: &World, bodies: &[crate::body::VoxelBody]) {
        let t = std::time::Instant::now();
        let act: Vec<IVec3> = std::mem::take(&mut self.active).into_iter().map(|(x, y, z)| IVec3::new(x, y, z)).filter(|&w| self.vol(w) > 0).collect();
        self.stats.active_last = act.len();
        self.stats.active_max = self.stats.active_max.max(act.len());
        let mut changed: Vec<u64> = Vec::new();
        let mut moved = 0u64;
        let before = std::mem::take(&mut self.flow);
        self.landings.clear();
        // pass 1: fall
        moved += self.fall(world, &act, bodies, &before, &mut changed);
        // pass 2: sideways, per face, from the snapshot after the fall
        // (four runs in order, since the awake cells are: a merge sorts them)
        let mut faces: Vec<u64> = Vec::with_capacity(act.len() * 4);
        for (axis, d) in [(0u8, IVec3::X), (1u8, IVec3::Z)] {
            faces.extend(act.iter().map(|&w| pk(w, axis)));
            faces.extend(act.iter().map(|&w| pk(w - d, axis)));
        }
        faces.sort();
        faces.dedup();
        // A pass moves a quarter of a cell at most and a wave half as far
        // as it should go. Falling water empties a cell in one step: the
        // level behind it follows in two passes a step.
        for _ in 0..2 {
            let flux = self.spread(world, &faces);
            moved += self.apply(&flux, &mut changed);
        }
        self.column_current(world);
        // (a few runs in order: a merge sorts them)
        changed.sort();
        changed.dedup();
        // wake changed cells and their neighbours, and cells on open pipes (wet only), in bulk
        let mut wake: Vec<u64> = Vec::with_capacity(changed.len() * 7 + self.pipes.len() * 2);
        wake.extend_from_slice(&changed);
        for n in NEIGH {
            // (each a run in order: moved by one cell, the cells keep their order)
            wake.extend(changed.iter().map(|&k| pk(unpk(k).0 + n, 0)));
        }
        // a cell on an open pipe stays awake; its neighbours only if its volume changes
        for &((x, y, z, axis), _) in &self.pipes {
            let a = IVec3::new(x, y, z);
            wake.extend([pk(a, 0), pk(a + if axis == 0 { IVec3::X } else { IVec3::Z }, 0)]);
        }
        wake.sort();
        wake.dedup();
        let wake: Vec<(i32, i32, i32)> = wake.into_iter().map(|k| key(unpk(k).0)).filter(|&(x, y, z)| self.vol(IVec3::new(x, y, z)) > 0).collect();
        // (sets built in one go from what is in order and once each: a
        // cell at a time, a set of tens of thousands took milliseconds)
        self.active = union(std::mem::take(&mut self.active), wake);
        self.render_dirty = union(std::mem::take(&mut self.render_dirty), changed.iter().map(|&k| key(unpk(k).0)).collect());
        self.stats.moved_last = moved;
        self.stats.steps += 1;
        self.stats.step_us_last = t.elapsed().as_micros() as u64;
        self.stats.step_us_max = self.stats.step_us_max.max(self.stats.step_us_last);
    }

    /// What goes through each of `faces` in one sideways pass, from the levels
    /// as they stand: from where, to where and how much. Nothing is moved
    /// yet, but the flux built up in the pipes is.
    fn spread(&mut self, world: &World, faces: &[u64]) -> Vec<(IVec3, IVec3, u16)> {
        let mut flux: Vec<(IVec3, IVec3, u16)> = vec![];
        // what can be told of each face before any water moves
        let ahead = self.ahead(faces, SIDES_PER_PART, |reader, heads: &mut show::Heads, face| {
            let (a, axis) = unpk(face);
            reader.side(a, if axis == 0 { IVec3::X } else { IVec3::Z }, heads)
        });
        // (for the few faces at cells not looked at before)
        let mut heads = show::Heads::default();
        // how far up the walk from a full cell has come in this pass:
        // the cells under that stay full while the pass lasts
        // (no cell is as low as this)
        const NOT_LIFTED: i32 = i32::MIN;
        let mut lifted = tally::Tally::new(NOT_LIFTED);
        let mut inflow = tally::Tally::new(0);
        let mut outflow = tally::Tally::new(0);
        let old_pipes = std::mem::take(&mut self.pipes);
        let mut oi = 0;
        let mut keep: Vec<((i32, i32, i32, u8), i32)> = vec![];
        let pipe_key = |p: &((i32, i32, i32, u8), i32)| pk(IVec3::new(p.0 .0, p.0 .1, p.0 .2), p.0 .3);
        for (&fk, side) in faces.iter().zip(ahead) {
            let (a, axis) = unpk(fk);
            let (x, y, z) = (a.x, a.y, a.z);
            let d = if axis == 0 { IVec3::X } else { IVec3::Z };
            let b = a + d;
            // both lists are sorted: walk the old pipes alongside
            while oi < old_pipes.len() && pipe_key(&old_pipes[oi]) < fk {
                oi += 1;
            }
            let old = if oi < old_pipes.len() && pipe_key(&old_pipes[oi]) == fk { old_pipes[oi].1 } else { 0 };
            let side = match side {
                Some(side) => side,
                None => loop {
                    match show::Reader::new(self).side(a, d, &mut heads) {
                        Ok(side) => break side,
                        Err(cell) => {
                            self.geo(world, cell);
                        }
                    }
                },
            };
            // closed or nothing to move: the pipe empties
            let Some(show::Side { k, va, vb, ta, tb, heads: [head_a, head_b] }) = side else { continue };
            let dl = head_a.0 - head_b.0;
            let mut pipe = old * PIPE_KEEP_NUM / PIPE_KEEP_DEN + dl * PIPE_GAIN_NUM / PIPE_GAIN_DEN * k / 4;
            let mut want = dl / SPREAD_DIV * k / 4 + pipe / FLUX_ONE;
            if dl.abs() < SPREAD_DIV && pipe.abs() < FLUX_ONE {
                pipe = 0; // at rest: let the water settle
            }
            let (mut src, dst, mut vs, mut amount) = if want >= 0 { (a, b, va, want) } else { (b, a, vb, -want) };
            // Free jets do not exert hydrostatic pressure. A supported
            // layer can still feed one over a lip.
            if self.down.contains_key(&src) {
                continue;
            }
            if vs < if src == a { ta } else { tb } {
                pipe = 0;
                want = 0;
            }
            // Water too thin to spread does not push either. A head too
            // small to move a unit built up a flux all the same, which
            // was thrown away the step it could have moved one: the two
            // cells were awake for good and nothing ever flowed.
            if want == 0 && (if pipe > 0 { va < ta } else { vb < tb }) {
                pipe = 0;
            }
            let mut dst = dst;
            let mut free = self.cap(world, dst).saturating_sub(self.vol(dst)) as i32;
            let mut share = 4;
            if want != 0 && free / 4 < amount {
                // Water does not give: what is pushed into a full cell
                // under an open column lifts the top of that column, as
                // far as the level it is pushed from.
                let (head, head_y) = if src == a { head_a } else { head_b };
                let mut top = dst;
                let mut room = 0;
                // (64 cells up at most, of which those gone over
                // before in this pass are not looked at again)
                let known = Some(lifted.get(dst)).filter(|&y| y != NOT_LIFTED);
                top.y = known.unwrap_or(dst.y);
                for _ in top.y - dst.y..64 {
                    room = i32::from(self.cap(world, top).saturating_sub(self.vol(top))) - inflow.get(top);
                    let up = top + IVec3::Y;
                    if room > 0 || self.face(world, top, IVec3::Y) == 0 || self.cap(world, up) == 0 {
                        break;
                    }
                    top = up;
                }
                if known != Some(top.y) {
                    for y in dst.y..top.y {
                        *lifted.get_mut(IVec3::new(dst.x, y, dst.z)) = top.y;
                    }
                }
                if top != dst && room > 0 && self.level(world, top, self.vol(top)) < head {
                    // Every layer of the column is pushed by the same
                    // head. Only the flux that builds up face by face
                    // is stable over that depth.
                    amount = amount.min((pipe / FLUX_ONE * want.signum()).max(0));
                    dst = top;
                    // The head it is pushed by is the top of its own
                    // column: that is the water that goes. Taken out
                    // of the full cell under it, it would leave a gap
                    // with no level in the middle of the water, and
                    // the water round the gap would never come to rest.
                    src.y = head_y;
                    vs = self.vol(src);
                    free = self.cap(world, dst).saturating_sub(self.vol(dst)) as i32;
                    // the layers under it come in together
                    share = 2;
                }
            }
            // A cell gives up to half of itself through a face (3 m/s in
            // two passes), and no more than it holds in all.
            let gives = (vs as i32 / 2).min(vs as i32 - outflow.get(src));
            let mut f = if want == 0 { 0 } else { amount.min(gives).min(free / share).max(0) };
            if f > 0 {
                // a cell takes what is lifted into it and what comes in at its sides
                let had = inflow.get_mut(dst);
                f = f.min(free - *had);
                *had += f;
                *outflow.get_mut(src) += f;
            }
            if want != 0 && f < amount {
                // capped: keep only what actually flowed (no wind-up)
                pipe = pipe.signum() * pipe.abs().min(f * FLUX_ONE);
            }
            if f > 0 {
                // A wave front breaking into shallow, exposed water loses
                // part of its head in turbulence. Record that momentum in
                // the same units as a stream hitting the surface. A pipe
                // feeding a tank underneath its surface cannot make spray.
                if self.vol(dst + IVec3::Y) == 0 && !self.down.contains_key(&dst) && self.vol(dst) < vs {
                    let head = (dl.abs() as f32 / LEVEL as f32) * 0.2;
                    let speed = (2.0 * crate::physics::GRAVITY_MS2 * head).sqrt().min(6.);
                    let shallow = 1. - f32::from(self.vol(dst)) / f32::from(vs);
                    let pulse = (f as f32 * speed * shallow / 3.).round() as i32;
                    if pulse > 0 {
                        *self.landings.entry(dst).or_default() += pulse;
                    }
                }
                flux.push((src, dst, f as u16));
            }
            if pipe != 0 {
                keep.push(((x, y, z, axis), pipe));
            }
        }
        self.pipes = keep;
        flux
    }

    /// Apply a batch of transfers; cells whose volume changed are appended to
    /// `changed` (in key order, unique per call).
    fn apply(&mut self, flux: &[(IVec3, IVec3, u16)], changed: &mut Vec<u64>) -> u64 {
        let mut delta: Vec<(u64, i32)> = Vec::with_capacity(flux.len() * 2);
        let mut moved = 0;
        for &(a, b, f) in flux {
            delta.push((pk(a, 0), -(f as i32)));
            delta.push((pk(b, 0), f as i32));
            moved += f as u64;
            let d = (b - a) * f as i32;
            *self.flow.entry(a).or_default() += d;
            *self.flow.entry(b).or_default() += d;
        }
        delta.sort_unstable_by_key(|e| e.0);
        let mut i = 0;
        while i < delta.len() {
            let k = delta[i].0;
            let mut d = 0;
            while i < delta.len() && delta[i].0 == k {
                d += delta[i].1;
                i += 1;
            }
            if d != 0 {
                let w = unpk(k).0;
                let v = self.vol(w) as i32 + d;
                debug_assert!(v >= 0);
                self.set_vol(w, v as u16);
                changed.push(k);
            }
        }
        moved
    }

    /// What `one` finds for each of `keys` from the water as it stands,
    /// where that can be told without working out the geometry of a cell
    /// first (`None` where it cannot). The keys are gone over in parts
    /// of `per_part`, several at a time: nothing is changed, and what is found for one
    /// does not depend on what was found for another.
    fn ahead<T: Send, M: Default>(&self, keys: &[u64], per_part: usize, one: impl Fn(&show::Reader, &mut M, u64) -> show::Known<T> + Sync) -> Vec<Option<T>> {
        let part = |keys: &[u64]| -> Vec<Option<T>> {
            let reader = show::Reader::new(self);
            let mut memo = M::default();
            keys.iter().map(|&key| one(&reader, &mut memo, key).ok()).collect()
        };
        if keys.len() < 2 * per_part {
            return part(keys);
        }
        use rayon::prelude::*;
        // (few and large: what a part finds out about a column it does
        // not share with the next)
        let pool = crate::gen::tick_workers();
        let size = keys.len().div_ceil(pool.current_num_threads()).max(per_part);
        let parts: Vec<Vec<Option<T>>> = pool.install(|| keys.par_chunks(size).map(part).collect());
        parts.into_iter().flatten().collect()
    }

    /// Solid-grid writes for every water cell whose display may be stale.
    pub fn render_writes(&mut self, world: &World) -> Vec<(IVec3, MaterialId)> {
        let t = std::time::Instant::now();
        let mut dirty: Vec<u64> = std::mem::take(&mut self.render_dirty).into_iter().map(|(x, y, z)| pk(IVec3::new(x, y, z), 0)).collect();
        // a level shows in the cells around it too (one axis at a time: the
        // cells that changed lie together, and most of what is around one
        // is around the next as well)
        for d in [IVec3::Z, IVec3::Y, IVec3::X] {
            let step = pk(d, 0) - pk(IVec3::ZERO, 0);
            let mut around = Vec::with_capacity(dirty.len() * 3);
            // (three runs in order: a merge sorts them)
            around.extend(dirty.iter().map(|&k| k - step));
            around.extend_from_slice(&dirty);
            around.extend(dirty.iter().map(|&k| k + step));
            around.sort();
            around.dedup();
            dirty = around;
        }
        let ahead = self.ahead(&dirty, SHOWN_PER_PART, |reader, levels: &mut show::Levels, cell| reader.shown(unpk(cell).0, levels));
        // (for the few cells with ground or water not looked at before)
        let mut levels = show::Levels::default();
        // Which cells show something new is decided in order; what each
        // writes into its own cells is worked out after, many at a time,
        // and comes out in the same order.
        let mut pieces: Vec<Piece> = Vec::new();
        for (k, shown) in dirty.into_iter().zip(ahead) {
            let w = unpk(k).0;
            let shown = match shown {
                Some(shown) => shown,
                None => loop {
                    match show::Reader::new(self).shown(w, &mut levels) {
                        Ok(shown) => break shown,
                        Err(cell) => {
                            self.geo(world, cell);
                        }
                    }
                },
            };
            let show::Shown::Still(still) = shown else {
                let mut falling = vec![];
                self.falling_writes(world, w, &mut falling);
                if !falling.is_empty() {
                    pieces.push(Piece::Ready(falling));
                }
                continue;
            };
            let (c, i) = Self::chunk_of(w);
            let ch = self.chunks.get_or_new(c);
            if ch.shown[i] == still.0 {
                continue;
            }
            ch.shown[i] = still.0;
            pieces.push(Piece::Still { w, still, cut: self.passages.get(&w).copied() });
        }
        let run = |pieces: &[Piece]| {
            let mut out = vec![];
            for piece in pieces {
                match piece {
                    Piece::Ready(ready) => out.extend_from_slice(ready),
                    &Piece::Still { w, still, cut } => still_writes(world, w, still, cut, &mut out),
                }
            }
            out
        };
        let writes = if pieces.len() < 2 * STILL_PER_PART {
            run(&pieces)
        } else {
            use rayon::prelude::*;
            let pool = crate::gen::tick_workers();
            let size = pieces.len().div_ceil(4 * pool.current_num_threads()).max(STILL_PER_PART);
            let parts: Vec<Vec<(IVec3, MaterialId)>> = pool.install(|| pieces.par_chunks(size).map(run).collect());
            parts.concat()
        };
        self.stats.cells_written += writes.len() as u64;
        self.stats.display_us_max = self.stats.display_us_max.max(t.elapsed().as_micros() as u64);
        writes
    }

    /// Units in flight (splashes).
    pub fn airborne(&self) -> i64 {
        self.flights.iter().map(|f| f.units as i64).sum()
    }

    /// All water: in cells and in flight.
    pub fn held(&self) -> i64 {
        self.total + self.airborne()
    }

    /// Does the volume add up: total + airborne = initial + sources − sinks?
    pub fn balanced(&self) -> bool {
        self.held() == self.initial + self.sources - self.sinks
    }

    /// A body entering the water at `speed` m/s throws `units` of water out
    /// of the surface around its footprint (`centre ± half`, solid cells):
    /// `SPLASH_JETS` jets from the rim outwards, each taken from the top
    /// wet cell of the column it starts in. Water that is not there is not
    /// thrown. Deterministic from `seed`.
    pub fn splash(&mut self, tick: u64, lo: Vec3, hi: Vec3, units: i64, speed: f32, seed: u64) {
        let cs = SIDE;
        let cm = crate::VOXEL_M;
        let (centre, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        // the surface lies between the body's bottom and top
        let y0 = wcell(lo.floor().as_ivec3()).y - 1;
        let y1 = wcell(hi.floor().as_ivec3()).y.min(y0 + 16);
        let mut rng = crate::rng::Rng::new(seed ^ tick.wrapping_mul(0x2545_F491_4F6C_DD1D));
        let per = (units / SPLASH_JETS as i64).clamp(0, FULL as i64) as u16;
        if per == 0 {
            return;
        }
        let up = (speed * 0.55).clamp(1.0, 4.5);
        let out = (speed * 0.3).clamp(0.5, 2.5);
        for j in 0..SPLASH_JETS {
            let a = (j as f32 + rng.f32()) * std::f32::consts::TAU / SPLASH_JETS as f32;
            let dir = Vec3::new(a.cos(), 0.0, a.sin());
            let rim = centre + Vec3::new(dir.x * half.x, 0.0, dir.z * half.z) + dir * cs as f32 * 0.5;
            let col = wcell(rim.floor().as_ivec3());
            // top wet cell of the column across the body's height
            let mut src = None;
            for y in (y0..=y1).rev() {
                let w = IVec3::new(col.x, y, col.z);
                if self.vol(w) > 0 {
                    src = Some(w);
                    break;
                }
            }
            let Some(w) = src else { continue };
            let v = self.vol(w);
            let take = per.min(v);
            self.set_vol(w, v - take);
            self.total -= take as i64;
            self.wake(w);
            self.render_dirty.insert(key(w));
            // a ballistic arc back down to the height it left from
            let level = (w.y * cs) as f32 + cs as f32 * (v as f32 / FULL as f32).min(1.0);
            let from = Vec3::new(rim.x, level, rim.z);
            let vh = out * (0.6 + 0.8 * rng.f32());
            let vu = up * (0.7 + 0.6 * rng.f32());
            let time = 2.0 * vu / crate::physics::GRAVITY_MS2;
            let steps = ((time * crate::sim::TICK_HZ as f32).round() as u64).max(1);
            let to_pos = from + dir * (vh * time / cm);
            let to = IVec3::new(wcell(to_pos.floor().as_ivec3()).x, w.y, wcell(to_pos.floor().as_ivec3()).z);
            self.flights.push(Flight { units: take, from, vel: (dir * vh + Vec3::Y * vu) / cm, launch: tick, land: tick + steps, src: w, to });
        }
    }

    /// Launch water from a tool. Sweep each tick of the ballistic arc across
    /// voxel faces so thin walls intercept the jet.
    pub fn spray(&mut self, world: &World, tick: u64, from: Vec3, direction: Vec3) -> bool {
        let Some(dir) = direction.try_normalize() else { return false };
        if !from.is_finite() || !dir.is_finite() || !open_cell(world, from.floor().as_ivec3()) {
            return false;
        }
        // Sample the disk of a 10 cm nozzle on the voxel lattice. Launch
        // from the same point so a nearby wall cannot be skipped. The rim
        // diverges by 8 cm per metre. Keep the axial ray for precise aim.
        let radius = RES / 2;
        let (right, up) = dir.any_orthonormal_pair();
        let mut offsets = Vec::new();
        for y in 0..=radius {
            for x in -radius..=radius {
                if (y > 0 || x > 0) && x * x + y * y <= radius * radius {
                    offsets.push((right * x as f32 + up * y as f32) * (0.16 / RES as f32));
                }
            }
        }
        // Opposite parcels have equal mass, including the integer remainder.
        // The command supplies exactly four litres.
        let units = FULL / 2;
        let count = 2 * offsets.len() as u16 + 1;
        let share = units / count;
        let extra = units % count;
        self.sources += i64::from(units);
        self.launch_jet(world, tick, from, dir, share + extra % 2);
        for (i, offset) in offsets.into_iter().enumerate() {
            let amount = share + u16::from(i < usize::from(extra / 2));
            self.launch_jet(world, tick, from, (dir + offset).normalize(), amount);
            self.launch_jet(world, tick, from, (dir - offset).normalize(), amount);
        }
        true
    }

    fn launch_jet(&mut self, world: &World, tick: u64, from: Vec3, dir: Vec3, units: u16) {
        let mut jet = Flight { units, from, vel: dir * (SPRAY_SPEED / crate::VOXEL_M), launch: tick, land: tick, src: Flight::EXTERNAL, to: Flight::EXTERNAL };
        jet.forecast(world, tick);
        self.flights.push(jet);
    }
    /// Sweep each airborne portion before deposition. The landing column
    /// cannot tell which solid face a jet actually struck. It may already
    /// have flowed down several cells by the end of this tick.
    pub(crate) fn contacts(&mut self, world: &World, bodies: &[crate::body::VoxelBody], tick: u64) -> Vec<Hit> {
        self.now = tick;
        let mut impacts = vec![];
        if self.flights.is_empty() {
            return impacts;
        }
        let cm = crate::VOXEL_M;
        let mut thrown = vec![];
        let mut renewed = vec![];
        let mut flights = std::mem::take(&mut self.flights);
        // What each one meets is looked for many at a time, and nothing is
        // changed by it. What comes of it is worked out in order.
        let met = self.meetings(world, bodies, &flights, tick);
        for (index, (f, met)) in flights.iter_mut().zip(met).enumerate() {
            let Some(Met { start, end, ground, struck, hit, max }) = met else { continue };
            let delta = end - start;
            if let Some((body, normal, at)) = struck {
                let mass = f32::from(f.units) / f32::from(UNIT);
                // The water takes the speed of the face it met along
                // its normal, spreads over it and leaves again; the
                // body gets exactly the momentum the water lost.
                let arriving = f.sample(tick).1 * cm;
                let face = body.motion().at(at);
                let slip = arriving - face;
                let approach = -slip.dot(normal);
                let along = slip + normal * approach;
                let inside = normal == Vec3::ZERO;
                if inside || approach > 0.0 {
                    // Slow water lies down on a body the grid knows as
                    // a floor. On anything thinner it stays a parcel
                    // and runs off the edge.
                    let gentle = approach < SETTLE_MS;
                    let floor = normal.y > 0.7 && gentle && along.length() < SETTLE_MS && hit.is_some_and(|h| self.face(world, h.1, IVec3::NEG_Y) == 0);
                    // under the surface it is part of the pool again
                    // and so is water a body closed over: the grid
                    // knows what the body leaves it room for.
                    let settles = inside || floor || world.material(at.floor().as_ivec3()) == WATER;
                    if !settles {
                        let fan = fan(normal, approach, tick, index, f.units);
                        // Water does not stand on a body the grid cannot
                        // hold it on: it keeps running until it is off.
                        let run = if !gentle {
                            along * SLIDE
                        } else if along.length() < RUNOFF_MS {
                            along.try_normalize().or(fan.try_normalize()).unwrap_or(Vec3::X) * RUNOFF_MS
                        } else {
                            along
                        };
                        let leaving = face + run + normal * (approach * REBOUND) + fan;
                        self.impacts.entry(body.id).or_default().push(body, at, arriving - leaving, mass);
                        impacts.push(Hit { body: body.id, cell: hit.map_or(IVec3::ZERO, |h| h.0.cell) });
                        f.from = at + normal * 0.05;
                        f.vel = leaving / cm;
                        f.launch = tick;
                        renewed.push(index);
                        continue;
                    }
                    if !inside {
                        self.impacts.entry(body.id).or_default().push(body, at, slip, mass);
                    }
                } else {
                    // the face is moving away faster than the water follows
                    continue;
                }
            }
            if let (None, Some(g)) = (&struck, ground) {
                // On the ground the water spreads the same way before it
                // lies down. A quarter of what goes into water hard comes up
                // out of it again.
                let normal = g.normal.as_vec3();
                let arriving = f.sample(tick).1 * cm;
                let approach = -arriving.dot(normal);
                let at = start + delta * max;
                if g.material != WATER && approach > SETTLE_MS {
                    impacts.push(Hit { body: 0, cell: g.cell });
                    f.from = at + normal * 0.05;
                    f.vel = (arriving + normal * approach) * SLIDE / cm + (normal * (approach * REBOUND) + fan(normal, approach, tick, index, f.units)) / cm;
                    f.launch = tick;
                    renewed.push(index);
                    continue;
                }
                if g.material == WATER && approach > CROWN_MS && f.units >= 4 {
                    let units = f.units / 4;
                    f.units -= units;
                    let vel = (Vec3::Y * (approach * CROWN) + fan(Vec3::Y, approach, tick, index, units)) / cm;
                    let up = Flight { units, from: at + Vec3::Y * 0.5, vel, launch: tick, land: tick, src: Flight::EXTERNAL, to: Flight::EXTERNAL };
                    thrown.push(up);
                }
            }
            if let Some((face, at)) = hit {
                impacts.push(face);
                f.to = at;
                f.land = tick;
            } else if f.src == Flight::EXTERNAL && f.land == tick && (f.to != Flight::EXTERNAL || world.is_loaded(end.floor().as_ivec3())) {
                // The surface moved, drained or broke before a jet arrived.
                // A splash, by contrast, hands its mass back to the fluid
                // grid when it falls to the height it left, even over air.
                // It is still falling: go on from here.
                (f.from, f.vel) = f.sample(tick);
                f.launch = tick;
                renewed.push(index);
            }
        }
        renewed.extend(flights.len()..flights.len() + thrown.len());
        flights.extend(thrown);
        let mut next = renewed.into_iter().peekable();
        let anew = flights.iter_mut().enumerate().filter(|(i, _)| next.next_if_eq(i).is_some()).map(|(_, f)| f).collect();
        Flight::forecast_all(anew, world, tick);
        self.flights = flights;
        impacts
    }

    /// What each of `flights` meets first on its way through `tick`: the
    /// ground or a body (`None` for one that is not on its way).
    fn meetings<'a>(&self, world: &World, bodies: &'a [crate::body::VoxelBody], flights: &[Flight], tick: u64) -> Vec<Option<Met<'a>>> {
        // Transform each body's bounds once for the whole batch. Only a
        // segment crossing the box needs a sweep in the body's local grid.
        let targets: Vec<_> = bodies.iter().map(|b| (b, b.world_aabb())).collect();
        let turn = crate::sim::DT as f32 / crate::VOXEL_M;
        let part = |flights: &[Flight]| -> Vec<Option<Met<'a>>> {
            let ways: Vec<_> = flights.iter().map(|f| (tick > f.launch && tick <= f.land).then(|| (f.sample(tick - 1).0, f.sample(tick).0))).collect();
            // Most bodies are nowhere near any of this water.
            let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            for (start, end) in ways.iter().flatten() {
                lo = lo.min(start.min(*end));
                hi = hi.max(start.max(*end));
            }
            let (lo, hi) = (lo.floor() - 1.0, hi.ceil() + 1.0);
            let near: Vec<_> = targets.iter().filter(|(_, (min, max))| !(hi.cmplt(*min).any() || lo.cmpgt(*max).any())).collect();
            let mut cells = Cells::new(world);
            ways.into_iter().map(|way| way.map(|(start, end)| self.meeting(&mut cells, &near, start, end, turn))).collect()
        };
        if flights.len() < 2 * FLIGHTS_PER_PART {
            return part(flights);
        }
        use rayon::prelude::*;
        let parts: Vec<_> = crate::gen::tick_workers().install(|| flights.par_chunks(FLIGHTS_PER_PART).map(part).collect());
        parts.into_iter().flatten().collect()
    }

    /// One way of [`Self::meetings`]. `turn` takes a speed in m/s to cells
    /// a tick.
    fn meeting<'a>(&self, cells: &mut Cells, targets: &[&(&'a crate::body::VoxelBody, (Vec3, Vec3))], start: Vec3, end: Vec3, turn: f32) -> Met<'a> {
        // A splash starts on a wet surface and must be able to leave it.
        let wet = end.y - start.y <= 0. || cells.material(floor(start)) != WATER;
        let ground = Flight::sweep(cells, start, end, wet);
        let mut max = ground.as_ref().map_or(1., |h| h.t);
        let mut hit = ground.map(|h| (Hit { body: 0, cell: h.cell }, Flight::destination(h)));
        let mut struck = None;
        if !targets.is_empty() {
            let lo = start.min(end).floor() - 1.0;
            let hi = start.max(end).ceil() + 1.0;
            for &&(b, (min, max_corner)) in targets {
                if hi.cmplt(min).any() || lo.cmpgt(max_corner).any() {
                    continue;
                }
                // Seen from the body, the water also comes at it with the
                // speed the body has: a blade can strike water that is
                // slower than it is, or standing in the air.
                let from = start + b.motion().at(start) * turn;
                if let Some(h) = b.raycast(from, end - from, max) {
                    if h.t <= max {
                        max = h.t;
                        let at = from + (end - from) * max;
                        let surface = (at + h.normal * 0.01).floor().as_ivec3();
                        hit = Some((Hit { body: b.id, cell: h.local_cell }, wcell(surface)));
                        struck = Some((b, h.normal, at));
                    }
                }
            }
        }
        Met { start, end, ground, struck, hit, max }
    }

    // A hit can finish inside a full water cell. Follow open faces
    // from the impact, never a neighbouring compartment behind a wall.
    fn deposit(&mut self, world: &World, f: &mut Flight) {
        const LIMIT: usize = 2048;
        // Water that went in under the surface comes up to it: there
        // is room there, however much full water lies around.
        if self.cap(world, f.to) == 0 {
            // It met something solid: it is on the side it came from,
            // never through to what lies behind. Only water that
            // something was built around comes out of it the nearest
            // way, on along its path as well.
            let (at, vel) = f.sample(f.land);
            let before = if f.land > f.launch { f.sample(f.land - 1).0 } else { f.from };
            let shut_in = !matches!(world.material(before.floor().as_ivec3()), AIR | WATER);
            let back = -vel.normalize_or_zero();
            let mut found = None;
            for k in 1..=2 * SIDE {
                let ways = [
                    Some(before + back * k as f32).filter(|_| shut_in),
                    shut_in.then(|| before - back * k as f32),
                    Some(at + back * k as f32).filter(|_| !shut_in),
                ];
                found = ways.into_iter().flatten().map(|p| wcell(p.floor().as_ivec3())).find(|&w| self.cap(world, w) > self.vol(w));
                if found.is_some() {
                    break;
                }
            }
            if let Some(w) = found {
                f.to = w;
            }
        }
        for _ in 0..64 {
            let full = self.vol(f.to) >= self.cap(world, f.to);
            if full && (self.cap(world, f.to) == 0 || self.face(world, f.to, IVec3::Y) > 0) {
                f.to += IVec3::Y;
            } else {
                break;
            }
        }
        let mut queue = VecDeque::from([f.to]);
        let mut seen = crate::fasthash::FastSet::default();
        seen.insert(f.to);
        while let Some(w) = queue.pop_front() {
            let v = self.vol(w);
            let put = self.cap(world, w).saturating_sub(v).min(f.units);
            if put > 0 {
                self.set_vol(w, v + put);
                self.total += i64::from(put);
                self.wake(w);
                self.render_dirty.insert(key(w));
                f.units -= put;
            }
            if f.units == 0 || seen.len() >= LIMIT {
                break;
            }
            for d in [IVec3::NEG_Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z, IVec3::Y] {
                let next = w + d;
                if !seen.contains(&next) && self.face(world, w, d) > 0 {
                    queue.push_back(next);
                    seen.insert(next);
                }
            }
        }
    }

    /// Put the water landing at `tick` back into the fluid at the face
    /// it struck. Return any excess to its source on the next tick.
    pub fn land(&mut self, world: &World, tick: u64) {
        self.now = tick;
        if !self.flights.iter().any(|f| f.land <= tick) {
            return;
        }
        let mut keep = Vec::with_capacity(self.flights.len());
        for mut f in std::mem::take(&mut self.flights) {
            if f.land > tick {
                keep.push(f);
                continue;
            }
            if f.to == Flight::EXTERNAL {
                self.sinks += i64::from(f.units);
                continue;
            }
            let units = f.units;
            let wet = self.vol(f.to) > 0;
            self.deposit(world, &mut f);
            if wet && units > f.units {
                if self.arrivals.len() == crate::effects::MAX_IMPACTS {
                    self.arrivals.pop_front();
                }
                self.arrivals.push_back((tick, f.to, units - f.units));
            }
            if f.units > 0 {
                f.to = if f.src == Flight::EXTERNAL { wcell(f.from.floor().as_ivec3()) } else { f.src };
                // A return is a pending deposit, with no second impact.
                f.land = tick + 1;
                f.launch = f.land;
                keep.push(f);
            }
        }
        self.flights = keep;
    }

    /// Transfer up to 1024 litres through connected faces around the nozzle.
    /// Prefer low layers when filling and the surface when draining. The
    /// frontier is bounded even in open air or a fully flooded river.
    pub fn pump(&mut self, world: &World, at: IVec3, drain: bool) -> i64 {
        self.pump_up_to(world, at, drain, 1024)
    }

    /// [`Water::pump`] for up to `litres` (1024 at most). Draining less than
    /// that takes nothing from above the nozzle.
    pub fn pump_up_to(&mut self, world: &World, at: IVec3, drain: bool, litres: u16) -> i64 {
        let most = i64::from(litres.min(1024)) * i64::from(FULL) / 8;
        let start = wcell(at);
        if !world.is_loaded(at) || self.cap(world, start) == 0 || (drain && self.vol(start) == 0) {
            return 0;
        }
        let mut frontier = BTreeSet::new();
        let mut seen = BTreeSet::from([key(start)]);
        frontier.insert((0, 0, key(start)));
        let mut left = most;
        for _ in 0..384 {
            let Some((_, _, (x, y, z))) = frontier.pop_first() else { break };
            let w = IVec3::new(x, y, z);
            let v = self.vol(w);
            let room = if drain { v } else { self.cap(world, w).saturating_sub(v) };
            let units = i64::from(room).min(left);
            if units > 0 {
                let delta = if drain { -units } else { units };
                self.set_vol(w, (i64::from(v) + delta) as u16);
                self.total += delta;
                if drain {
                    self.sinks += units;
                } else {
                    self.sources += units;
                }
                self.render_dirty.insert(key(w));
                self.wake(w);
                left -= units;
                if left == 0 {
                    break;
                }
            }
            for d in NEIGH {
                let next = w + d;
                let off = next - start;
                // (a trickle is drawn off at the nozzle's own level: it does not
                // reach up into water that is falling past it)
                let over = drain && litres < 1024 && off.y > 0;
                if over || off.abs().max_element() > 8 || seen.contains(&key(next)) || (drain && self.vol(next) == 0) || self.face(world, w, d) == 0 {
                    continue;
                }
                seen.insert(key(next));
                // A full column must not consume the search budget before
                // we reach the free surface. Cross it only if necessary.
                let rank = if drain {
                    -off.y
                } else if self.vol(next) >= self.cap(world, next) {
                    16 - off.y
                } else {
                    off.y
                };
                frontier.insert((rank, off.length_squared(), key(next)));
            }
        }
        most - left
    }

    /// Move water between two ports in one transaction. The outlet's
    /// layer is the maximum delivery head. A full receiver throttles
    /// the intake. Neither port can create, discard or double count water.
    pub fn transfer(&mut self, world: &World, from: IVec3, to: IVec3, litres: u16) -> i64 {
        let intake = wcell(from);
        let outlet = wcell(to);
        if intake == outlet || litres == 0 || !open_cell(world, from) || !open_cell(world, to) || self.vol(intake) == 0 {
            return 0;
        }
        let request = i64::from(litres.min(crate::sim::PUMP_LITRES)) * i64::from(UNIT);
        // Ports reach laterally through connected faces in their own
        // layer. Gravity, rather than the pump search, fills lower layers.
        let mut reserved = BTreeSet::new();
        let mut plan = |start: IVec3, supply: bool, limit: i64| {
            let mut order = VecDeque::from([start]);
            let mut left = limit;
            let mut entries = vec![];
            if !reserved.insert(key(start)) {
                return (0, entries);
            }
            while let Some(p) = order.pop_front() {
                let v = self.vol(p);
                if supply && v == 0 {
                    continue;
                }
                let amount = if supply { v } else { self.cap(world, p).saturating_sub(v) };
                let n = left.min(i64::from(amount));
                if n > 0 {
                    entries.push((p, n));
                    left -= n;
                }
                if left == 0 {
                    break;
                }
                for d in [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
                    let q = p + d;
                    if (q - start).abs().max_element() <= 8 && !reserved.contains(&key(q)) && self.face(world, p, d) > 0 {
                        order.push_back(q);
                        reserved.insert(key(q));
                    }
                }
            }
            (limit - left, entries)
        };
        let (available, withdraw) = plan(intake, true, request);
        if available == 0 {
            return 0;
        }
        let (moved, deliver) = plan(outlet, false, available);
        for (entries, sign) in [(withdraw, -1), (deliver, 1)] {
            let mut left = moved;
            for (p, amount) in entries {
                if left == 0 {
                    break;
                }
                let n = left.min(amount);
                self.set_vol(p, (i64::from(self.vol(p)) + sign * n) as u16);
                self.wake(p);
                self.render_dirty.insert(key(p));
                left -= n;
            }
            debug_assert_eq!(left, 0);
        }
        moved
    }

    /// Order-independent hash of all volumes (save/replay checks).
    pub fn state_hash(&self) -> u64 {
        let mut keys: Vec<&IVec3> = self.chunks.keys().collect();
        keys.sort_by_key(|c| (c.x, c.y, c.z));
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for c in keys {
            for (i, &v) in self.chunks[c].vol.iter().enumerate() {
                if v != 0 {
                    h ^= (i as u64) << 32 ^ v as u64 ^ ((c.x as u64) << 48) ^ ((c.y as u64) << 40) ^ ((c.z as u64) << 56);
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        }
        let mut drops: Vec<_> = self.down.iter().map(|(&w, &v)| (w.to_array(), v)).collect();
        drops.sort_unstable();
        for ([x, y, z], v) in drops {
            h ^= pk(IVec3::new(x, y, z), 0) ^ u64::from(v);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        for &((x, y, z, a), v) in &self.pipes {
            h ^= (x as u64) << 40 ^ (y as u64) << 20 ^ z as u64 ^ (a as u64) << 62 ^ (v as u32 as u64) << 8;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        for f in &self.flights {
            for v in [
                f.units as u64,
                f.launch,
                f.land,
                f.from.x.to_bits() as u64,
                f.vel.y.to_bits() as u64,
                (f.to.x as u64) << 32 ^ f.to.z as u32 as u64,
                f.src.y as u32 as u64,
            ] {
                h ^= v;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        h ^ self.total as u64
    }

    /// Recount (tests): Σ volumes, cells below 0 (impossible with u16) or over capacity.
    pub fn audit(&mut self, world: &World) -> (i64, usize) {
        let cells: Vec<IVec3> = self
            .chunks
            .iter()
            .flat_map(|(c, ch)| {
                ch.vol.iter().enumerate().filter(|(_, &v)| v > 0).map(move |(i, _)| {
                    let i = i as i32;
                    *c * WC + IVec3::new(i % WC, (i / WC) % WC, i / (WC * WC))
                })
            })
            .collect();
        let mut sum = 0i64;
        let mut over = 0;
        for w in cells {
            let v = self.vol(w);
            sum += v as i64;
            if v > self.cap(world, w) {
                over += 1;
            }
        }
        (sum, over)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::STONE;
    use crate::replay::{parse_replay, write_replay};
    use crate::scene::{block, dm, dmf};
    use crate::sim::{run_headless, Command, Sim};
    use crate::world::EditShape;

    /// Thousands of parcels are followed in parts on several cores, through
    /// a reader that skips open air: each must meet exactly what it meets
    /// alone, by a plain ray through the world, on both sides of the origin.
    #[test]
    fn a_crowd_of_parcels_meets_what_each_would_alone() {
        let mut world = World::with_chunks(IVec3::new(3, 3, 3));
        world.fill_box(IVec3::ZERO, IVec3::new(96, 9, 96), STONE);
        world.fill_box(IVec3::new(0, 9, 0), IVec3::new(48, 20, 96), WATER);
        let h = |i: i32, k: i32| (crate::rng::hash2(7, i, k) % 10_000) as f32 / 10_000.;
        for i in 0..200 {
            let p = (Vec3::new(h(i, 0), h(i, 1), h(i, 2)) * 90.).as_ivec3();
            world.write_cells(&[(p, STONE)]);
        }
        let cells: Vec<_> = (0..4096).map(|i| (IVec3::new(40 + i % 16, 40 + i / 16 % 16, 40 + i / 256), STONE)).collect();
        let mut near = crate::body::VoxelBody::from_world_cells(1, &cells);
        near.angvel = Vec3::new(1., 4., 2.);
        let mut far = near.clone();
        far.id = 2;
        far.pos += Vec3::X * 5_000.;
        let bodies = [near, far];
        let flights: Vec<Flight> = (0..6000)
            .map(|i| Flight {
                units: 8,
                from: Vec3::new(h(i, 3), h(i, 4), h(i, 5)) * 110. - 8.,
                vel: (Vec3::new(h(i, 6), h(i, 7), h(i, 8)) - 0.5) * 900.,
                launch: 0,
                land: 1000,
                src: Flight::EXTERNAL,
                to: Flight::EXTERNAL,
            })
            .collect();
        let water = Water::new();
        let (mut ground, mut struck, mut open) = (0, 0, 0);
        for tick in 1..4 {
            let together = water.meetings(&world, &bodies, &flights, tick);
            assert_eq!(together.len(), flights.len());
            for (f, met) in flights.iter().zip(together) {
                let met = met.expect("on its way");
                let (start, end) = (f.sample(tick - 1).0, f.sample(tick).0);
                let wet = end.y <= start.y || world.material(start.floor().as_ivec3()) != WATER;
                let (lo, hi) = (start.min(end).floor().as_ivec3(), start.max(end).floor().as_ivec3() + IVec3::ONE);
                let steps = (hi - lo).element_sum() as u32 + 1;
                let ray = crate::raycast::raycast_cells(&world, lo, hi, start, end - start, steps, |m| blocks_ray(m) || (wet && m == WATER));
                assert_eq!(met.ground, ray.hit().filter(|h| h.t <= 1.), "{start} to {end}");
                let alone = water.meetings(&world, &bodies, std::slice::from_ref(f), tick).remove(0).unwrap();
                assert_eq!(met.max, alone.max);
                assert_eq!(met.struck.map(|s| (s.0.id, s.1, s.2)), alone.struck.map(|s| (s.0.id, s.1, s.2)));
                assert_eq!(met.hit.map(|h| h.1), alone.hit.map(|h| h.1));
                ground += i32::from(met.ground.is_some());
                struck += i32::from(met.struck.is_some());
                open += i32::from(met.hit.is_none());
            }
        }
        assert!(ground > 500 && struck > 50 && open > 500, "{ground} on the ground, {struck} on the body, {open} on their way");
        // and so are the landings foretold for all of them at once
        let mut together = flights.clone();
        Flight::forecast_all(together.iter_mut().collect(), &world, 0);
        for (mut alone, f) in flights.into_iter().zip(together) {
            alone.forecast(&world, 0);
            assert_eq!(alone, f);
        }
    }

    #[test]
    fn a_sheet_of_drops_hits_each_near_cell_once_and_misses_every_distant_body() {
        use crate::body::VoxelBody;
        let world = World::with_chunks(dm(2, 1, 1));
        let mut water = Water::new();
        let mut bodies = vec![];
        for id in 0..512 {
            let cell = dm(17 + 8 * (id / 128), 16 + (id / 16) % 8, 16 + id % 16);
            let cells: Vec<_> = block(IVec3::splat(RES), STONE).iter().map(|c| (c.0 + cell, c.1)).collect();
            bodies.push(VoxelBody::from_world_cells(id as u64 + 1, &cells));
            if id < 128 {
                let from = cell.as_vec3() + dmf(-0.5, 0.5, 0.5);
                assert!(water.spray(&world, 0, from, Vec3::X));
            }
        }
        let drops = water.flights.len();
        let hits = water.contacts(&world, &bodies, 1);
        assert_eq!(hits.len(), drops);
        for (i, h) in hits.iter().enumerate() {
            // the jets come in the order of the bodies they were aimed at
            assert_eq!(h.body, (i * 128 / drops) as u64 + 1);
            assert_eq!(h.cell.x, 0);
        }
    }

    /// `n` chunks of solid stone with the given air rooms carved out.
    fn rock(n: IVec3, rooms: &[(IVec3, IVec3)]) -> World {
        let mut w = World::with_chunks(n);
        w.fill_box(IVec3::ZERO, n * CHUNK, STONE);
        for &(min, max) in rooms {
            w.fill_box(min, max, AIR);
        }
        w
    }

    fn fill(w: &mut World, min: IVec3, max: IVec3) {
        w.fill_box(min, max, WATER);
    }

    /// `steps` steps of the water (it takes one every other tick).
    fn run(sim: &mut Sim, steps: usize) {
        for _ in 0..2 * steps {
            sim.step();
        }
    }

    #[test]
    fn pump_fills_a_well_without_crossing_its_wall_and_drains_it() {
        let bottom = dm(2, 2, 2);
        let top = bottom + dm(8, 16, 8);
        let mut sim = Sim::new(rock(dm(1, 1, 1), &[(bottom, top), (bottom + dm(10, 0, 0), top + dm(10, 0, 0))]));
        let pulse = 128 * i64::from(FULL);
        assert_eq!(sim.water.pump(&sim.world, bottom, false), pulse);
        run(&mut sim, 20);
        assert_eq!(sum_in(&sim.water, bottom, top), pulse);
        assert_eq!(sim.water.pump(&sim.world, bottom, false), 0);
        assert_eq!(sim.water.pump(&sim.world, top - IVec3::ONE, true), pulse);
        run(&mut sim, 20);
        assert_eq!(sim.water.total, 0);
        assert!(sim.water.balanced());
        assert_eq!(sim.world.material(bottom), AIR);
    }

    fn sum_in(wt: &Water, min: IVec3, max: IVec3) -> i64 {
        let (a, b) = (wcell(min), wcell(max - IVec3::ONE));
        let mut s = 0;
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    s += wt.vol(IVec3::new(x, y, z)) as i64;
                }
            }
        }
        s
    }

    /// A blob released in a closed box, 10 000 steps: the integer
    /// total never changes and no cell exceeds its capacity.
    #[test]
    fn closed_box_balance() {
        let (lo, hi) = (dm(4, 4, 4), dm(36, 28, 36));
        let mut world = rock(dm(2, 1, 2), &[(lo, hi)]);
        // an uneven floor: a stone step inside the box
        world.apply_edit(1 << 42, EditShape::Box { min: dm(4, 4, 4), max: dm(15, 9, 36) }, STONE);
        fill(&mut world, dm(24, 16, 24), dm(34, 26, 34));
        let mut sim = Sim::new(world);
        let start = sim.water.total;
        // wake the whole blob
        for z in 12..17 {
            for y in 8..13 {
                for x in 12..17 {
                    sim.water.wake(IVec3::new(x, y, z));
                }
            }
        }
        let mut max_active = 0;
        for i in 0..10_000 {
            run(&mut sim, 1);
            max_active = max_active.max(sim.water.stats.active_last);
            if i % 1000 == 999 {
                let (sum, over) = sim.water.audit(&sim.world);
                assert_eq!(sum + sim.water.airborne(), start, "step {i}");
                assert_eq!(over, 0, "step {i}");
            }
        }
        assert_eq!(sim.water.total, start);
        // it spread over the lower floor (y 4..) and came to rest; the step top stays dry
        assert!(sim.water.vol(wcell(dm(20, 4, 6))) > 0);
        assert_eq!(sim.water.vol(wcell(dm(8, 10, 20))), 0);
        assert_eq!(sim.water.stats.active_last, 0, "water should settle");
        eprintln!("closed box: {} units, 10000 steps, peak active {max_active}, settled", start);
    }

    /// Water falling through a hole in the floor of a tank is driven by
    /// the water over it and nothing else. It used to run off sideways as
    /// fast as the grid can move a unit once a cell next to the hole had
    /// run dry, and landed metres from under the hole.
    #[test]
    fn water_leaves_a_hole_no_faster_than_its_depth_drives_it() {
        let (tank, room) = ((dm(4, 40, 4), dm(24, 52, 24)), (dm(2, 2, 2), dm(60, 38, 60)));
        let mut world = rock(dm(2, 2, 2), &[tank, room, (dm(10, 38, 8), dm(14, 40, 18))]);
        fill(&mut world, tank.0, tank.1.with_y(44 * RES));
        let mut sim = Sim::new(world);
        for (x, z) in (2..12).flat_map(|x| (2..12).map(move |z| (x, z))) {
            sim.water.wake(IVec3::new(x, 20, z));
        }
        // 40 cm of water over a hole 20 cm deep, and what stirs the drops apart
        let most = (2.0 * crate::physics::GRAVITY_MS2 * 0.6).sqrt() + 0.27;
        let (mut drops, mut fastest) = (0, 0.0_f32);
        for _ in 0..600 {
            sim.step();
            // (the ones that met something are on a course of their own)
            for f in sim.water.flights.iter().filter(|f| f.launch == sim.water.now && f.from.y > 36.0 * RES as f32) {
                drops += 1;
                fastest = fastest.max(f.vel.length() * crate::VOXEL_M);
            }
        }
        assert!(drops > 500, "{drops} drops");
        assert!(fastest <= most, "{fastest} m/s out of a head of {most} m/s");
    }

    /// A 0.4 m channel and a low tunnel carry finite water from a
    /// reservoir into two basins; a chamber behind a full wall stays dry.
    #[test]
    fn channel_and_tunnel_reach_both_basins() {
        let reservoir = (dm(4, 20, 4), dm(20, 40, 20));
        let channel = (dm(20, 34, 10), dm(44, 40, 14)); // 4 cells = 0.4 m wide
        let basin_a = (dm(44, 4, 4), dm(60, 40, 20));
        let tunnel = (dm(8, 20, 20), dm(12, 24, 44)); // 0.4 m × 0.4 m
        let basin_b = (dm(4, 4, 44), dm(20, 24, 60));
        let sealed = (dm(44, 4, 44), dm(60, 40, 60));
        let mut world = rock(dm(2, 2, 2), &[reservoir, channel, basin_a, tunnel, basin_b, sealed]);
        fill(&mut world, reservoir.0, reservoir.1);
        let mut sim = Sim::new(world);
        let start = sim.water.total;
        for z in 2..10 {
            for y in 10..20 {
                for x in 2..10 {
                    sim.water.wake(IVec3::new(x, y, z));
                }
            }
        }
        run(&mut sim, 3000);
        let (a, b, s) = (sum_in(&sim.water, basin_a.0, basin_a.1), sum_in(&sim.water, basin_b.0, basin_b.1), sum_in(&sim.water, sealed.0, sealed.1));
        eprintln!("channel and tunnel: basin A {a}, basin B {b}, sealed {s}, reservoir {} (units)", sum_in(&sim.water, reservoir.0, reservoir.1));
        assert!(a > 0, "channel water reached basin A");
        assert!(b > 0, "tunnel water reached basin B");
        assert_eq!(s, 0, "no flux through a full wall");
        let (sum, over) = sim.water.audit(&sim.world);
        assert_eq!((sum + sim.water.airborne(), over), (start, 0));
    }

    /// Water put down among a thousand dry cells is found and counted.
    #[test]
    fn a_large_mostly_dry_edit_can_still_start_a_pool() {
        let mut world = World::with_chunks(IVec3::splat(2));
        let mut water = Water::new();
        let mut cells: Vec<_> = (0..1024).map(|i| (IVec3::new(i % 32 * 2, i / 32, 0), crate::material::ids::STONE)).collect();
        cells.extend(block(IVec3::splat(RES), WATER).iter().map(|c| (c.0 + 32, WATER)));
        let cs = world.write_cells(&cells);
        assert!(cs.runs.len() > 512);
        water.on_world_change(&world, &cs);
        assert_eq!(water.total, i64::from(UNIT));
    }

    /// Placing a block into a full closed reservoir is refused before
    /// anything changes; with room left the water is displaced and conserved.
    #[test]
    fn placement_displaces_or_is_refused() {
        let room = (dm(8, 8, 8), dm(24, 24, 24));
        let mut world = rock(dm(1, 1, 1), &[room]);
        fill(&mut world, room.0, room.1);
        let mut sim = Sim::new(world);
        let total = sim.water.total;
        let before = sim.world.content_hash();
        sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: dm(14, 14, 14), max: dm(18, 18, 18) }, material: STONE });
        sim.step();
        assert_eq!(sim.counters.rejected_no_room, 1);
        assert_eq!(sim.world.content_hash(), before, "nothing changed");
        assert_eq!(sim.water.total, total);

        // half full: room to displace
        let mut world = rock(dm(1, 1, 1), &[room]);
        fill(&mut world, room.0, dm(24, 16, 24));
        let mut sim = Sim::new(world);
        let total = sim.water.total;
        sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: dm(10, 8, 10), max: dm(22, 14, 22) }, material: STONE });
        for _ in 0..200 {
            sim.step();
        }
        assert_eq!(sim.counters.rejected_no_room, 0);
        assert_eq!(sim.counters.commands_applied, 1);
        assert_eq!(sim.water.total, total, "displaced, not destroyed");
        assert_eq!(sim.water.stats.displace_lost, 0);
        let (sum, over) = sim.water.audit(&sim.world);
        assert_eq!((sum, over), (total, 0));
    }

    /// Save during active flow, load, advance 300 water steps: the
    /// totals, the source/sink accounting and every cell volume match.
    #[test]
    fn save_mid_flow_and_continue() {
        let reservoir = (dm(4, 20, 4), dm(20, 40, 20));
        let basin = (dm(24, 4, 4), dm(60, 30, 28));
        let make = || {
            let mut world = rock(dm(2, 2, 1), &[reservoir, basin]);
            fill(&mut world, reservoir.0, reservoir.1);
            world
        };
        let fresh = make();
        let mut live = Sim::new(make());
        // open the wall between reservoir and basin, then add a water source
        live.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: dm(20, 20, 8), max: dm(24, 30, 16) }, material: AIR });
        for _ in 0..40 {
            live.step();
        }
        live.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: dm(30, 26, 10), max: dm(34, 28, 14) }, material: WATER });
        for _ in 0..60 {
            live.step();
        }
        assert!(live.water.stats.active_last > 0, "still flowing when saved");
        let text = write_replay(&live.log);
        let mut loaded = run_headless(fresh, &parse_replay(&text).unwrap(), live.tick);
        assert_eq!(loaded.water.state_hash(), live.water.state_hash());
        for _ in 0..600 {
            live.step();
            loaded.step();
        }
        assert_eq!(loaded.water.total, live.water.total);
        assert_eq!((loaded.water.sources, loaded.water.sinks), (live.water.sources, live.water.sinks));
        assert_eq!(loaded.water.state_hash(), live.water.state_hash());
        assert_eq!(loaded.digest(), live.digest());
        assert!(live.water.balanced());
        assert!(live.water.sources > 0);
    }
}
