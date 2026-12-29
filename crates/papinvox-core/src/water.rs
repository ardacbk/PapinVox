//! Water.
//!
//! The land's openings make a net of 10 cm columns (`water/net.rs`) on
//! which the shallow-water equations run at 60 Hz (`water/flow.rs`): water
//! has a level and momentum, runs down valleys and through pipes, piles up
//! behind what is in its way and swings back. Where it pours over a lip it
//! falls through the air as a sheet (`water/fall.rs`). Bodies float in it,
//! stand in its way and are carried and turned by it, and take from it
//! exactly what they get (`water/couple.rs`); buckets and tubs carry it off
//! (`water/hold.rs`).
//!
//! Volume is counted in whole units and moves in whole units: it adds up to
//! the last one. Natural water (a river, a lake) that nothing touches is
//! not in the net at all. It costs nothing, and yet it runs: a river has
//! the current its [`River`] gives it. Where something touches it, the net
//! takes it over as it is, as far as the disturbance goes, and lets go
//! of it again when it has died down.

mod chart;
mod couple;
mod drain;
mod fall;
mod flow;
mod ground;
mod hold;
mod keep;
mod net;
mod sheet;
mod show;
mod slab;
#[cfg(test)]
mod tests;
mod turn;

use crate::body::VoxelBody;
use crate::crew::{survey, Task};
use crate::fasthash::FastMap;
use crate::material::ids::WATER;
use crate::material::{blocks_ray, is_empty};
use crate::physics::{WaterForce, GRAVITY_MS2 as G, WATER_DENSITY};
use crate::sim::DT;
use crate::world::{brick_of, Brick, ChangeSet, EditShape, Patch, PreparedPatches, World, BRICK, BRICKS_PER_AXIS, CHUNK};
use crate::VOXEL_M;
use glam::{IVec3, Vec2, Vec3};
use std::collections::{BTreeMap, BTreeSet};

pub use chart::{Chart, Foot, Scale, Surface, ACROSS, FASTEST, SCALES};
pub use fall::{cube, landing, Drop, Falling, Hit, Landing, Sheet, Veil};
pub(crate) use fall::{Nappe, FRINGE};
pub use hold::Held;
pub(crate) use keep::{get, get_force, put, put_force};
pub(crate) use turn::Scene;
pub use turn::Sight;

use drain::Hanging;
use fall::{column_of, landing_node, Air, Lip};
use flow::{Flow, Rain, Stirred};
use ground::{beside, Before, Column, Ground, SIDES, SKY};
use net::{Net, State, Stay, ABOVE};

/// Units in one cell of water.
pub const PART: i32 = 256;
/// Units in a litre and in a cubic metre.
pub const LITRE: i64 = 512 * PART as i64;
pub const UNITS_PER_M3: f32 = 1000.0 * LITRE as f32;
/// Units a step that come in through one column: a litre, at 6 m/s.
const MOUTH: i64 = LITRE;
/// What plunges into water spreads by this share of its way down, to each
/// side.
const PLUME: f32 = 0.2;
/// Units that come down in a tick and do not plunge: a drop or two.
const DRIP: i32 = MOUTH as i32 / 8;

/// Muzzle speed of a [`Water::spray`] jet, metres per second.
pub const SPRAY_SPEED: f32 = 8.0;
/// Litres in one shot of it.
pub const SPRAY_LITRES: i64 = 4;
/// Drops one shot flies in.
const SPRAY_DROPS: i32 = 16;

/// Steps water has to be at rest before it is left alone.
const REST: u8 = 90;
/// What counts as at rest: speed in m/s, level in cells.
const QUIET_MS: f32 = 0.02;
const QUIET: f32 = 0.15;
/// How long a river has to run steadily before it is left alone like that,
/// steps, and what counts as steady in all of that time: speed in m/s, level
/// in cells. (A lake that fills up behind a dam rises faster than that, one
/// as big as a valley too.)
const STEADY_FOR: u8 = 180;
const STEADY_MS: f32 = 0.01;
const STEADY: f32 = 0.03;
/// What wakes water that was left alone.
const STIR_MS: f32 = 0.05;
const STIR: f32 = 0.35;
/// Nodes nothing needs any more are cleared away this often, ticks.
const TIDY: u64 = 64;
/// How often a body looks for natural falls it stands in, ticks.
const SHOWER: u64 = 8;
/// A quake sloshes about so many columns of water, whole pools of them as far
/// as they go into that, and wakes so many a tick: its first, weak waves give
/// it the time. (It shakes everything else to pieces meanwhile, and that has
/// to be worked out too.)
const SLOSHES: usize = 9_000;
const ROUSED: usize = 300;
/// How much higher waves have to be meanwhile to wake the water beside them:
/// those of the quake die out there, and a dam that breaks is still felt. The
/// more is stepped already, the higher.
const ROUGH: f32 = 40.0;
/// Ticks until it is known which those are.
const LOOKS_ROUND: u64 = 20;

/// A natural river: how much runs from each 10 cm column to the next, and
/// the water in the air where it goes over a ledge. What comes into a
/// column goes out of it, to the unit.
pub struct River {
    flux: Box<Flux>,
    veils: Box<Veils>,
    bed: Box<Bed>,
}

type Flux = dyn Fn(Column, usize) -> Option<i32> + Send + Sync;
type Veils = dyn Fn(Column) -> Vec<Veil> + Send + Sync;
type Bed = dyn Fn(Column) -> Option<(i32, i32)> + Send + Sync;

impl River {
    /// `flux(c, axis)`: units a tick from column `c` (x and z in 10 cm) to
    /// the next one along x (`axis` 0) or z (1); None off the river.
    /// `veils(c)`: what falls through the air of the column. What comes down
    /// in one ([`Veil::reach`]) runs on from there. `bed(c)`: the layer
    /// over the still water and how deep it is, cells; None off the river.
    pub fn new(
        flux: impl Fn(Column, usize) -> Option<i32> + Send + Sync + 'static,
        veils: impl Fn(Column) -> Vec<Veil> + Send + Sync + 'static,
        bed: impl Fn(Column) -> Option<(i32, i32)> + Send + Sync + 'static,
    ) -> Self {
        Self { flux: Box::new(flux), veils: Box::new(veils), bed: Box::new(bed) }
    }

    fn bed(&self, c: Column) -> Option<(i32, i32)> {
        (self.bed)(c)
    }

    fn flux(&self, c: Column, axis: usize) -> Option<i32> {
        (self.flux)(c, axis)
    }

    fn veils(&self, c: Column) -> Vec<Veil> {
        (self.veils)(c)
    }

    /// The falls that start at the ledge in column `c`.
    fn falls(&self, c: Column) -> impl Iterator<Item = Veil> + '_ {
        let past = SIDES.map(|s| beside(c, s));
        past.into_iter().flat_map(move |d| self.veils(d).into_iter().filter(move |v| v.off == 0 && v.ledge(d) == c))
    }
}

/// The first water surface under `p` (cells), or over it if `p` is in water,
/// no more than `reach` cells down, as the cells of the world show it.
pub fn shown_surface(world: &World, p: Vec3, reach: i32) -> Option<f32> {
    let mut at = p.floor().as_ivec3();
    let low = at.y - reach;
    while at.y > low {
        if world.brick(brick_of(at)).is_none_or(|b| matches!(b, Brick::Empty)) {
            at.y = at.y.div_euclid(BRICK) * BRICK - 1;
            continue;
        }
        match world.material(at) {
            m if is_empty(m) => at.y -= 1,
            WATER => {
                while world.material(at) == WATER {
                    at.y += 1;
                }
                return Some(at.y as f32);
            }
            _ => return None,
        }
    }
    None
}

/// The water that a quake has yet to wake.
struct Sloshing {
    /// It is looked for until this tick, on another thread.
    due: u64,
    found: Option<Task<Vec<(Column, i32)>>>,
    /// The next of it last.
    left: Vec<(Column, i32)>,
}

/// The columns of water with nothing but air over it, each with a layer of
/// that water, in their order.
fn open_water(world: &World) -> Vec<(Column, i32)> {
    let mut chunks: Vec<IVec3> = world.chunk_coords().filter(|c| world.may_be_wet(*c * CHUNK, (*c + 1) * CHUNK - 1)).collect();
    chunks.sort_unstable_by_key(|c| (c.z, c.x, c.y));
    let found = crate::crew::share(&chunks, |c| {
        let mut out = vec![];
        for i in 0..BRICKS_PER_AXIS.pow(3) {
            let b = *c * BRICKS_PER_AXIS + IVec3::new(i % 4, i / 16, i / 4 % 4);
            let Some(brick) = world.brick(b) else { continue };
            // (by row and layer: what is water, and has none over it)
            let wet = brick.bits_where(&|m| m == WATER).into_iter().fold(0, |all, row| all | row);
            if wet == 0 {
                continue;
            }
            let layer = (7 - wet.leading_zeros() as i32 / 8).min(BRICK - 1);
            let y = b.y * BRICK + layer;
            let over = |k: i32| world.material(IVec3::new(b.x * BRICK + k % 2 * 4 + 2, y + 1, b.z * BRICK + k / 2 * 4 + 2));
            if (0..4).any(|k| is_empty(over(k))) {
                out.push(((b.x, b.z), y));
            }
        }
        out
    });
    found.concat()
}

/// What a quake sloshes of the `water` ([`open_water`]): whole pools, those
/// nearest to `from`, or the smallest ones first. Of a sea that is too large by
/// itself it is what lies nearest.
fn to_slosh(water: Vec<(Column, i32)>, from: Option<Column>) -> Vec<(Column, i32)> {
    let far = |c: Column| from.map_or(0, |f| (c.0 - f.0).pow(2) + (c.1 - f.1).pow(2));
    let mut left: FastMap<Column, i32> = water.iter().copied().collect();
    let mut pools: Vec<Vec<(Column, i32)>> = vec![];
    for (c, _) in &water {
        let Some(y) = left.remove(c) else { continue };
        let mut pool = vec![(*c, y)];
        let mut i = 0;
        while i < pool.len() {
            let (c, y) = pool[i];
            for d in SIDES.map(|s| beside(c, s)) {
                if left.get(&d).is_some_and(|o| (o - y).abs() < BRICK) {
                    pool.push((d, left.remove(&d).expect("just seen")));
                }
            }
            i += 1;
        }
        pools.push(pool);
    }
    pools.sort_by_cached_key(|p| (p.iter().map(|(c, _)| far(*c)).min(), p.len(), p[0]));
    let mut out = vec![];
    for mut pool in pools {
        if out.len() + pool.len() > SLOSHES {
            if !out.is_empty() {
                continue;
            }
            pool.sort_by_key(|(c, _)| (far(*c), *c));
            pool.truncate(SLOSHES);
        }
        out.append(&mut pool);
    }
    out
}

/// Is there somewhere for the water in `shape` to go if it is filled?
pub fn can_fill(world: &World, shape: &EditShape) -> bool {
    let (lo, hi) = shape.bounds();
    let size = IVec3::splat(BRICK);
    // (nearly always there is none, however large the shape)
    if !world.may_be_wet(lo - size, hi + size - 1) {
        return true;
    }
    let (a, b) = (lo.div_euclid(size), (hi - 1).div_euclid(size));
    let columns = || (a.z - 1..=b.z + 1).flat_map(move |z| (a.x - 1..=b.x + 1).map(move |x| (x, z)));
    let mut ground = Ground::new(world);
    if !columns().any(|c| ground.first_water(c, lo.y, hi.y - 1).is_some()) {
        return true;
    }
    columns().any(|c| {
        let outside = c.0 < a.x || c.0 > b.x || c.1 < a.z || c.1 > b.z;
        let from = if outside { lo.y } else { hi.y };
        (from..=hi.y).any(|y| ground.known(c, y) && ground.span(c, y).is_some_and(|s| s.hi > hi.y))
    })
}

/// Counts for the overlays and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaterStats {
    pub steps: u64,
    /// Units that went from one column to another in the last step.
    pub moved_last: i64,
    /// Columns stepped, their openings, and time of the last step, µs.
    pub columns: usize,
    pub openings: usize,
    pub step_us: u64,
}

pub struct Water {
    net: Net,
    flow: Flow,
    air: Air,
    bodies: couple::Bodies,
    /// Water carried by bodies, by their id.
    held: BTreeMap<u64, Held>,
    river: Option<River>,
    /// What came down on nodes, and its speed along x and z, for the next
    /// step to take up.
    rain: Vec<Rain>,
    /// What came down and is yet to be shared out, by node.
    landed: Vec<Rain>,
    /// Bricks that may show water that is not there any more.
    stale: Vec<IVec3>,
    /// What was done to the land and is yet to be followed.
    changes: Vec<ChangeSet>,
    /// The ground shakes.
    sloshing: Option<Sloshing>,
    /// What the world has to be given to show the water as it is.
    shown: PreparedPatches,
    /// What there is to see, for [`Water::publish`].
    sight: Sight,
    /// The ledger, in units: what natural water gave (less what went back
    /// to it), what was pumped in and what was drained or left the world.
    pub nature: i64,
    pub sources: i64,
    pub sinks: i64,
    pub stats: WaterStats,
}

impl Default for Water {
    fn default() -> Self {
        Self::new()
    }
}

impl Water {
    pub fn new() -> Self {
        Self {
            net: Net::default(),
            flow: Flow::default(),
            air: Air::default(),
            bodies: Default::default(),
            held: BTreeMap::new(),
            river: None,
            rain: vec![],
            landed: vec![],
            stale: vec![],
            changes: vec![],
            sloshing: None,
            shown: PreparedPatches::default(),
            sight: Sight::default(),
            nature: 0,
            sources: 0,
            sinks: 0,
            stats: WaterStats::default(),
        }
    }

    /// The water of a world: at rest, except where it has nothing to lean on.
    pub fn from_world(world: &World) -> Self {
        let mut w = Self::new();
        let mut ground = Ground::new(world);
        let (mut hangs, mut at) = (vec![], vec![]);
        for (c, y) in restless(world) {
            let mut cells = BTreeMap::new();
            w.loose(c, &ground.wet_layers(c), &mut cells);
            hangs.extend(cells.into_iter().filter(|(y, _)| ground.span(c, *y).is_some_and(|s| *y > s.lo + BRICK)).map(|(y, units)| (c, y, units)));
            if let Some(n) = w.net.node_at(&mut ground, c, y) {
                w.nature += w.net.wake(n);
            }
        }
        let mut from = Hanging::default();
        for (c, y, units) in hangs {
            w.nature += units;
            w.stale.extend((y..y + 4 * BRICK).step_by(8).map(|y| IVec3::new(c.0, y.div_euclid(BRICK), c.1)));
            match w.net.find(c, y).filter(|&n| w.net.nodes[n as usize].span.lo + BRICK >= y) {
                Some(n) => {
                    w.net.nodes[n as usize].vol += units as i32;
                    w.net.nodes[n as usize].settle();
                }
                None => w.left_hanging(&mut ground, (c, y, units), &mut from, &mut at),
            }
        }
        w.look_again(world, at);
        w
    }

    /// Give the natural water of this land its current.
    pub fn set_river(&mut self, river: Option<River>) {
        self.river = river;
        for n in self.net.sorted() {
            self.net.feed(self.river.as_ref(), n);
        }
        for lip in self.air.sheets.keys().copied().collect::<Vec<_>>() {
            self.recall(lip);
        }
    }

    // ---- what there is ----

    /// Units the net, the air and the bodies hold: all water that is not
    /// natural water at rest.
    pub fn total(&self) -> i64 {
        self.nature + self.sources - self.sinks
    }

    fn counted(&self) -> i64 {
        let standing: i64 = self.net.all().map(|(_, n)| n.counted()).sum();
        standing + self.airborne() + self.carried()
    }

    /// Does all the water add up?
    pub fn balanced(&self) -> bool {
        self.counted() == self.total()
    }

    /// Units falling or flying.
    pub fn airborne(&self) -> i64 {
        self.air.units()
    }

    /// Units carried by bodies.
    pub fn carried(&self) -> i64 {
        self.held.values().map(Held::units).sum()
    }

    /// Units in all the loaded world: what is counted and the natural water
    /// that nothing has touched, by its cells.
    pub fn all_units(&self, world: &World) -> i64 {
        let mut n = self.counted() + self.net.all().filter(|(_, n)| n.state == State::Rim).map(|(_, n)| i64::from(n.made)).sum::<i64>();
        let mut ground = Ground::new(world);
        for (c, chunk) in world.chunks.iter() {
            for (i, brick) in chunk.bricks().enumerate().filter(|(_, b)| water_brick(b)) {
                let i = i as i32;
                let l = IVec3::new(i % BRICKS_PER_AXIS, i / BRICKS_PER_AXIS % BRICKS_PER_AXIS, i / (BRICKS_PER_AXIS * BRICKS_PER_AXIS));
                let b = c * BRICKS_PER_AXIS + l;
                let wet = brick.bits_where(&|m| m == WATER);
                for (column, free) in ground.shares(b) {
                    for y in 0..BRICK {
                        let cells = layer_cells(&wet, &free, y);
                        if cells > 0 && self.net.find(column, b.y * BRICK + y).is_none() {
                            n += i64::from(cells) * i64::from(PART);
                        }
                    }
                }
            }
        }
        n
    }

    /// Units standing in the box of cells `lo..hi`.
    pub fn units_in(&self, world: &World, lo: IVec3, hi: IVec3) -> i64 {
        let size = IVec3::splat(BRICK);
        let (a, b) = (lo.div_euclid(size), (hi - 1).div_euclid(size));
        let columns: Vec<Column> = (a.z..=b.z).flat_map(|z| (a.x..=b.x).map(move |x| (x, z))).collect();
        let units = survey(
            || Ground::new(world),
            &columns,
            |ground, &c| {
                // (the part of the column that is in the box)
                let part = |c: i32, lo: i32, hi: i32| (lo.max(c * BRICK) - c * BRICK, hi.min(c * BRICK + BRICK) - c * BRICK);
                let (x, z) = (part(c.0, lo.x, hi.x), part(c.1, lo.z, hi.z));
                let share = ((x.1 - x.0) * (z.1 - z.0)) as f32 / 64.0;
                let mut n = 0;
                let nodes: Vec<_> = self.net.spans(c).map(|n| &self.net.nodes[n as usize]).filter(|n| n.span.lo < hi.y && lo.y < n.span.hi).collect();
                for node in &nodes {
                    let under = |y: i32| if y >= node.span.hi { node.vol } else { node.units_to(y as f32).min(node.vol) };
                    n += ((under(hi.y) - under(lo.y.max(node.span.lo))) as f32 * share) as i64;
                }
                // what the net does not hold, by its cells
                let row = ground::lanes(x.0, x.1);
                for by in a.y..=b.y {
                    let at = IVec3::new(c.0, by, c.1);
                    if !ground.brick(at).is_some_and(water_brick) {
                        continue;
                    }
                    let within = |lo: i32, hi: i32| ground::layers(lo - by * BRICK, hi - by * BRICK);
                    let held = nodes.iter().fold(0, |m, n| m | within(n.span.lo, n.span.hi));
                    let cells = row & within(lo.y, hi.y) & !held;
                    let wet = ground.wet(at);
                    n += wet[z.0 as usize..z.1 as usize].iter().map(|w| i64::from((w & cells).count_ones())).sum::<i64>() * i64::from(PART);
                }
                n
            },
        );
        units.into_iter().sum()
    }

    /// Litres standing in the box of cells `lo..hi`.
    pub fn litres_in(&self, world: &World, lo: IVec3, hi: IVec3) -> f32 {
        self.units_in(world, lo, hi) as f32 / LITRE as f32
    }

    /// The surface of the water at `p` (cells) or right under it, as a
    /// height in cells.
    pub fn surface(&self, world: &World, p: Vec3) -> Option<f32> {
        self.surface_under(world, p, 4 * BRICK)
    }

    /// The first water surface under `p`, or over it if `p` is in water, no
    /// more than `reach` cells down.
    pub fn surface_under(&self, world: &World, p: Vec3, reach: i32) -> Option<f32> {
        if let Some(n) = self.net.find(column_of(p), p.y.floor() as i32) {
            let n = &self.net.nodes[n as usize];
            return (n.vol > 0 && n.level - n.span.lo as f32 > flow::FILM).then_some(n.level);
        }
        shown_surface(world, p, reach)
    }

    /// Is there water at `p` (cells)?
    pub fn wet(&self, world: &World, p: Vec3) -> bool {
        self.surface(world, p).is_some_and(|s| p.y < s)
    }

    /// Speed of the water in the column at `p` (cells), m/s; none where
    /// there is no water.
    pub fn current(&self, world: &World, p: Vec3) -> Vec3 {
        let c = column_of(p);
        match self.net.find(c, p.y.floor() as i32) {
            Some(n) if p.y > self.net.nodes[n as usize].level + 1.0 => Vec3::ZERO,
            Some(n) if self.net.nodes[n as usize].state != State::Rim => self.speed(n),
            _ => match self.surface(world, p) {
                Some(y) if p.y < y + 1.0 => self.natural_current(c, chart::depth(world, p.with_y(y - 0.5).floor().as_ivec3())),
                _ => Vec3::ZERO,
            },
        }
    }

    /// Mean speed of the water that passes a node.
    fn speed(&self, n: u32) -> Vec3 {
        let (mut sum, mut q) = ([0.0f32; 2], [0.0f32; 2]);
        for e in self.net.ways(n) {
            let size = e.q.abs() as f32;
            sum[e.axis()] += e.u * size;
            q[e.axis()] += size;
        }
        let v = |k: usize| if q[k] > 0.0 { sum[k] / q[k] } else { 0.0 };
        Vec3::new(v(0), 0.0, v(1))
    }

    /// Speed of the untouched river in column `c`, `depth` cells deep there.
    fn natural_current(&self, c: Column, depth: f32) -> Vec3 {
        let Some(r) = &self.river else { return Vec3::ZERO };
        let side = |axis: usize| {
            let back = beside(c, (axis, -1));
            (r.flux(c, axis).unwrap_or(0) + r.flux(back, axis).unwrap_or(0)) as f32 * 0.5
        };
        Vec3::new(side(0), 0.0, side(1)) / flow::carried(1.0, depth, BRICK as f32)
    }

    /// Water on the move: where (cells), how fast (m/s) and how much of it
    /// passes, m³/s.
    pub fn flowing(&self) -> impl Iterator<Item = (Vec3, Vec3, f32)> + '_ {
        let found = self.net.awake(|n, node| {
            let v = self.speed(n);
            let depth = node.span.fill(node.level) * VOXEL_M;
            let (x, z) = node.middle();
            (v.length_squared() > 0.01 && depth > 0.0).then(|| (Vec3::new(x, node.level, z), v, v.length() * depth * 0.1))
        });
        found.into_iter()
    }

    /// Where water runs faster than `fast` m/s, and how: of about `most`
    /// columns that are stepped, picked out all over it.
    pub(crate) fn rapids(&self, fast: f32, most: usize) -> Vec<(Vec3, Vec3)> {
        let one_in = self.net.stepped().div_ceil(most).max(1) as u32;
        self.net.awake(|n, node| {
            if !crate::rng::hash2(0x4A91, node.col.0, node.col.1).is_multiple_of(one_in) {
                return None;
            }
            let v = self.speed(n);
            let (x, z) = node.middle();
            (v.length_squared() > fast * fast && node.span.fill(node.level) > 0.0).then(|| (Vec3::new(x, node.level, z), v))
        })
    }

    /// The sheets of water in the air: what lips pour now, and what they
    /// did before something shut them.
    pub fn sheets(&self) -> impl Iterator<Item = &Sheet> {
        self.air.all()
    }

    /// Loose drops, and what came down in the last step.
    pub fn drops(&self) -> &[Drop] {
        &self.air.drops
    }

    pub fn landings(&self) -> &[Landing] {
        &self.air.ends.landings
    }

    /// The water body `id` carries.
    pub fn held_by(&self, id: u64) -> Option<&Held> {
        self.held.get(&id)
    }

    /// Force of the water on body `id` in the last step.
    pub fn force_on(&self, id: u64) -> Option<WaterForce> {
        self.bodies.forces.get(&id).copied()
    }

    /// Columns that are stepped.
    pub fn active_count(&self) -> usize {
        self.net.stepped()
    }

    // ---- the land around it changes ----

    /// Natural water in land that comes in is at rest.
    pub(crate) fn on_chunk_loaded(&mut self, c: IVec3) {
        if self.net.is_empty() {
            return;
        }
        // water at the edge of the land so far can go on into it
        let n = BRICKS_PER_AXIS;
        for k in 0..n {
            for d in [(c.x * n - 1, c.z * n + k), (c.x * n + n, c.z * n + k), (c.x * n + k, c.z * n - 1), (c.x * n + k, c.z * n + n)] {
                let at: Vec<u32> = self.net.spans(d).collect();
                for m in at {
                    self.net.nodes[m as usize].known = i32::MIN;
                }
            }
        }
    }

    fn in_chunk(&self, c: IVec3) -> Vec<u32> {
        if self.net.is_empty() {
            return vec![];
        }
        let n = BRICKS_PER_AXIS;
        let (lo, hi) = (c.y * CHUNK, c.y * CHUNK + CHUNK);
        (0..n * n)
            .flat_map(|k| self.net.spans((c.x * n + k % n, c.z * n + k / n)))
            .filter(|&k| {
                let s = &self.net.nodes[k as usize].span;
                s.lo < hi && lo < s.hi
            })
            .collect()
    }

    /// Would the chunk's water come back the same if the land was made again?
    pub(crate) fn chunk_untouched(&self, c: IVec3) -> bool {
        self.in_chunk(c).iter().all(|&k| {
            let n = &self.net.nodes[k as usize];
            n.state == State::Rim || (n.state == State::Still && n.vol == 0 && !n.natural())
        })
    }

    pub(crate) fn on_chunk_unloaded(&mut self, c: IVec3) {
        let near = |k: Column| (k.0.div_euclid(BRICKS_PER_AXIS), k.1.div_euclid(BRICKS_PER_AXIS)) == (c.x, c.z);
        self.free_all(|d| d.over.iter().any(|o| near(o.0)));
        let gone = self.in_chunk(c);
        self.drop_nodes(&gone);
    }

    fn drop_nodes(&mut self, gone: &[u32]) {
        if gone.is_empty() {
            return;
        }
        for &n in gone {
            self.nature -= self.net.nodes[n as usize].counted();
            for m in self.net.beside(n).collect::<Vec<_>>() {
                self.net.nodes[m as usize].known = i32::MIN;
            }
        }
        self.net.remove(gone);
        self.bodies.unsettle();
    }

    /// Solid ground went in or out, or water was placed. That is followed at
    /// the end of the tick, or as soon as the net has to be true to the land
    /// (see [`Water::catch_up`]).
    pub(crate) fn on_world_change(&mut self, cs: &ChangeSet) {
        if !cs.bricks.is_empty() {
            self.changes.push(cs.clone());
        }
    }

    /// Follow what was done to the land since the last time, all of it
    /// together. The volume stays: what a new block takes the place of goes
    /// up or beside it.
    fn catch_up(&mut self, world: &World) {
        let changes = std::mem::take(&mut self.changes);
        if changes.is_empty() {
            return;
        }
        // the columns whose openings changed, near water
        let mut at: BTreeSet<Column> = BTreeSet::new();
        let mut over: BTreeSet<Column> = BTreeSet::new();
        let mut ground = Ground::new(world);
        let mut veils: FastMap<Column, Vec<Veil>> = FastMap::default();
        // the chunks with no water in or beside them: a house is a hundred
        // thousand bricks, and there is mostly none
        let mut dry: FastMap<IVec3, bool> = FastMap::default();
        self.air.unsettle(changes.iter().flat_map(|cs| cs.bricks.iter().copied()));
        for &b in changes.iter().flat_map(|cs| &cs.bricks) {
            let c = (b.x, b.z);
            let (foot, head) = (b.y * BRICK, b.y * BRICK + BRICK);
            // (in the way of falling water, or no longer)
            if let Some(river) = &self.river {
                let veils = veils.entry(c).or_insert_with(|| river.veils(c));
                self.rouse_falls(&mut ground, c, veils, foot, head);
            }
            let dry = dry.entry(b.div_euclid(IVec3::splat(BRICKS_PER_AXIS))).or_insert_with_key(|chunk| {
                let (lo, hi) = (*chunk * BRICKS_PER_AXIS - 1, (*chunk + 1) * BRICKS_PER_AXIS);
                self.net.none_in((lo.x, lo.z), (hi.x, hi.z)) && !world.may_be_wet(lo * BRICK, (hi + 1) * BRICK - 1)
            });
            if *dry {
                continue;
            }
            let (mut near, mut any) = (false, false);
            for n in self.net.spans(c).map(|n| &self.net.nodes[n as usize]).filter(|n| n.span.lo <= head && n.span.hi >= foot) {
                any = true;
                // (where it is dry, too, what there is to find has changed)
                near |= n.vol == 0 || n.known >= foot;
            }
            if near || self.water_near(&mut ground, b) {
                at.insert(c);
            } else if any {
                over.insert(c);
            }
        }
        // built well over the water: it has not looked that far up yet
        for &c in over.difference(&at) {
            for n in self.net.spans(c).collect::<Vec<_>>() {
                // (one that ends at a hole under water goes on doing so)
                if self.net.find(c, self.net.nodes[n as usize].span.hi).is_some() {
                    continue;
                }
                let node = &mut self.net.nodes[n as usize];
                if let Some(span) = ground.span(c, node.span.lo) {
                    node.span.hi = span.hi;
                }
            }
        }
        let mut lumps: BTreeMap<Column, BTreeMap<i32, i64>> = BTreeMap::new();
        let mut placed = 0;
        // (told by reference: those of a house are megabytes)
        let swaps: Vec<_> = changes.iter().map(ChangeSet::by_brick).collect();
        let swaps = || swaps.iter().flat_map(|s| s.iter());
        for s in swaps().filter(|s| (s.new == WATER) != (s.old == WATER)) {
            let c = (s.brick.x, s.brick.z);
            at.insert(c);
            for y in (0..BRICK).filter(|_| s.new == WATER) {
                let row = s.cells.iter().map(|w| (w >> (8 * y) & 0xFF).count_ones()).sum::<u32>();
                if row > 0 {
                    let units = i64::from(row) * i64::from(PART);
                    placed += units;
                    *lumps.entry(c).or_default().entry(s.brick.y * BRICK + y).or_insert(0) += units;
                }
            }
        }
        for bricks in changes.iter().map(|cs| &cs.bricks) {
            let (lo, hi) = bricks.iter().fold((bricks[0], bricks[0]), |(lo, hi), &b| (lo.min(b), hi.max(b)));
            self.net.holes_changed(lo, hi);
        }
        if at.is_empty() {
            return;
        }
        // layers one over the other stand on the lowest of them
        for layers in lumps.values_mut() {
            let mut foot = i32::MIN;
            let mut last = i32::MIN;
            let mut stand = BTreeMap::new();
            for (&y, &units) in layers.iter() {
                if y - 1 != last {
                    foot = y;
                }
                last = y;
                *stand.entry(foot).or_insert(0) += units;
            }
            *layers = stand;
        }
        let before = self.reopen(&mut at);
        // (a thin wall may give some of a column to the ones beside it)
        let around: Vec<Column> = at.iter().flat_map(|&c| SIDES.map(|s| beside(c, s))).collect();
        at.extend(around);
        let at: Vec<Column> = at.into_iter().collect();
        // (a natural ledge goes on pouring until the change is worked out)
        for &c in &at {
            if self.net.spans(c).all(|n| self.net.nodes[n as usize].natural()) {
                self.take_falls(world, c, 0);
            }
        }
        let mut from = Hanging { bare: at.clone(), before, ..Default::default() };
        // the water that was there, by the land as it was
        let land = Before::new(swaps());
        let had = survey(
            || Ground::before(world, &land),
            &at,
            |old, &c| {
                let wet = old.wet_layers(c);
                let mut loose = BTreeMap::new();
                self.loose(c, &wet, &mut loose);
                let spans: Vec<_> = loose.into_keys().filter_map(|y| old.span(c, y).map(|s| (s, old.natural_water(c, s)))).collect();
                (wet, spans)
            },
        );
        let mut natural = -placed;
        for (&c, (wet, spans)) in at.iter().zip(had) {
            // (what natural water it had, for when the land is as it was)
            for (span, water) in spans {
                if self.net.find(c, span.lo).is_none() {
                    self.net.make(c, span, water);
                }
            }
            let of = lumps.entry(c).or_default();
            for n in self.net.spans(c) {
                let n = &self.net.nodes[n as usize];
                *of.entry(n.span.lo).or_insert(0) += i64::from(n.vol);
                natural -= n.counted();
            }
            self.loose(c, &wet, of);
            natural += of.values().sum::<i64>();
        }
        self.nature += natural;
        self.sources += placed;
        let around = self.net.forget(&at);
        self.bodies.unsettle();
        let mut wet = vec![];
        let mut homeless = vec![];
        let of: Vec<(Column, i32)> = lumps.iter().flat_map(|(&c, all)| all.iter().filter(|l| *l.1 > 0).map(move |(&y, _)| (c, y))).collect();
        ground.learn(&of, ABOVE);
        for &c in &at {
            for (y, units) in lumps.remove(&c).unwrap_or_default() {
                if units <= 0 {
                    continue;
                }
                // (on the bed, or on the water that was put in just before)
                let on = ground.span(c, y).map(|s| self.net.find(c, y).map_or(s.lo, |n| self.net.nodes[n as usize].level as i32));
                if on.is_some_and(|on| y > on + BRICK) {
                    self.left_hanging(&mut ground, (c, y, units), &mut from, &mut wet);
                    continue;
                }
                let left = self.net.fill(&mut ground, c, y, units, true, &mut wet);
                if left > 0 {
                    homeless.push((c, y, left));
                }
            }
        }
        // Cells may still show water that has gone elsewhere. A node there
        // that knows it is dry keeps them from being taken for a pond.
        let shown = survey(|| Ground::new(world), &at, |ground, &c| ground.wet_bricks(c));
        for (&c, bricks) in at.iter().zip(shown) {
            for (b, wet) in bricks {
                self.stale.push(b);
                for y in (0..BRICK).filter(|y| wet >> y & 1 != 0).map(|y| b.y * BRICK + y) {
                    if self.net.find(c, y).is_none() {
                        if let Some(span) = ground.span(c, y) {
                            self.net.dry(c, span);
                        }
                    }
                }
            }
        }
        for (c, y, units) in homeless {
            self.squeeze(&mut ground, c, y, units, &mut wet);
        }
        // water beside the change that may run now
        let (lo, hi) = crate::bits::span_of(swaps().map(|s| (s.brick, s.cells)));
        let (lo, hi) = (lo.y, hi.y);
        for &c in &at {
            for side in SIDES {
                let d = beside(c, side);
                if let Some(y) = ground.first_water(d, lo - BRICK, hi + BRICK) {
                    wet.extend(self.net.node_at(&mut ground, d, y));
                }
            }
        }
        wet.extend(around);
        wet.sort_unstable();
        wet.dedup();
        wet.retain(|&n| self.net.nodes[n as usize].vol > 0);
        for &n in &wet {
            self.nature += self.net.wake(n);
        }
        self.net.open_all(world, self.river.as_ref(), &wet);
        self.net.settled();
    }

    /// Add up the water in the layers `wet` of column `c` that the net does
    /// not hold, each run of layers at its foot.
    fn loose(&self, c: Column, wet: &[(i32, i64)], out: &mut BTreeMap<i32, i64>) {
        let (mut foot, mut last) = (None, i32::MIN);
        for &(y, units) in wet {
            if y - 1 != last {
                foot = None;
            }
            last = y;
            if let Some(n) = self.net.find(c, y) {
                // (what goes on in a chink over it is part of it)
                foot = Some(self.net.nodes[n as usize].span.lo);
            } else {
                *out.entry(*foot.get_or_insert(y)).or_insert(0) += units;
            }
        }
    }

    /// Is there water in brick `b` or right beside it?
    fn water_near(&self, ground: &mut Ground, b: IVec3) -> bool {
        let c = (b.x, b.z);
        let nets = |c: Column| {
            self.net.spans(c).any(|n| {
                let n = &self.net.nodes[n as usize];
                n.vol > 0 && n.span.lo <= b.y * BRICK + 2 * BRICK && n.level >= (b.y * BRICK - BRICK) as f32
            })
        };
        let near = [IVec3::ZERO, IVec3::Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z];
        nets(c) || SIDES.iter().any(|&s| nets(beside(c, s))) || near.into_iter().any(|d| ground.brick(b + d).is_some_and(water_brick))
    }

    /// Water that hangs in the air of column `c` from layer `y` up falls.
    fn let_fall(&mut self, c: Column, y: i32, units: i64) {
        let layer = i64::from(64 * PART);
        let mut left = units;
        let mut y = y;
        while left > 0 {
            let lot = left.min(layer * i64::from(BRICK));
            let tall = ((lot + layer - 1) / layer) as i32;
            let mid = Vec3::new((c.0 * BRICK) as f32 + 4.0, y as f32 + 0.5 * tall as f32, (c.1 * BRICK) as f32 + 4.0);
            self.air.drop(Drop { pos: mid, vel: Vec3::ZERO, units: lot as i32, from: 0, age: 0 });
            left -= lot;
            y += tall;
        }
    }

    /// Water with no room left in its own column goes to the nearest one
    /// that has some.
    fn squeeze(&mut self, ground: &mut Ground, c: Column, y: i32, units: i64, at: &mut Vec<u32>) {
        let mut left = units;
        for r in 1i32..=24 {
            let ring = (-r..=r).flat_map(|z| (-r..=r).map(move |x| (x, z))).filter(|&(x, z)| x.abs().max(z.abs()) == r);
            for (x, z) in ring {
                let d = (c.0 + x, c.1 + z);
                if ground.known(d, y) {
                    let share = left.min((units / 8).max(i64::from(64 * PART)));
                    left -= share - self.net.fill(ground, d, y, share, false, at);
                    if left == 0 {
                        return;
                    }
                }
            }
        }
        self.sinks += left;
    }

    /// Take over the falls of the natural ledges that were woken.
    fn rouse(&mut self, world: &World, tick: u64) {
        for n in self.net.stirred() {
            let node = &mut self.net.nodes[n as usize];
            if std::mem::take(&mut node.fresh) && node.runs {
                let c = node.col;
                self.take_falls(world, c, tick);
            }
        }
    }

    fn take_falls(&mut self, world: &World, c: Column, tick: u64) {
        let Some(river) = &self.river else { return };
        for v in river.falls(c) {
            self.nature += self.air.take(world, &self.net, c, &v, tick);
        }
    }

    /// Wake the ledges whose water falls through column `c` between the
    /// layers `lo` and `hi`.
    /// (`veils`: what falls through it, [`River::veils`]).
    fn rouse_falls(&mut self, ground: &mut Ground, c: Column, veils: &[Veil], lo: i32, hi: i32) {
        for v in veils.iter().filter(|v| v.off <= v.reach && v.layers(0).1 > lo && v.layers(BRICK - 1).0 < hi) {
            if let Some(n) = self.net.node_at(ground, v.ledge(c), v.sill).filter(|&n| self.net.nodes[n as usize].natural()) {
                self.nature += self.net.wake(n);
            }
        }
    }

    /// Does the natural fall `v` from the ledge at `c` still go on by
    /// itself?
    fn untouched(net: &Net, world: &World, c: Column, v: &Veil) -> bool {
        match net.find(c, v.sill) {
            Some(n) => net.nodes[n as usize].state == State::Rim || net.nodes[n as usize].fresh,
            None => world.material(IVec3::new(c.0 * BRICK + BRICK / 2, v.sill, c.1 * BRICK + BRICK / 2)) == WATER,
        }
    }

    // ---- a tick ----

    /// One step of 1/60 s.
    pub fn step(&mut self, world: &World, bodies: &[VoxelBody], tick: u64) {
        let t = std::time::Instant::now();
        self.stats.steps += 1;
        if self.net.is_empty() && self.air.is_empty() && self.held.is_empty() && bodies.is_empty() {
            self.air.ends = Default::default();
            self.stats.moved_last = 0;
            self.stats.columns = 0;
            self.stats.openings = 0;
            self.stats.step_us = 0;
            return;
        }
        self.nature += self.bodies.enter(&mut self.net, world, self.river.as_ref(), bodies);
        let mut ground = Ground::new(world);
        let looks = self.river.is_some();
        for b in bodies.iter().filter(|b| looks && !b.sleeping && (tick + b.id).is_multiple_of(SHOWER)) {
            let (lo, hi) = b.world_aabb();
            let (a, z) = (column_of(lo), column_of(hi));
            for c in (a.0..=z.0).flat_map(|x| (a.1..=z.1).map(move |z| (x, z))) {
                let veils = self.river.as_ref().map_or(vec![], |r| r.veils(c));
                self.rouse_falls(&mut ground, c, &veils, lo.y as i32, hi.y as i32 + 1);
            }
        }
        self.net.open_awake(world, self.river.as_ref());
        self.rouse(world, tick);
        self.air.step(world, &self.net, bodies, tick);
        self.sinks += self.air.ends.lost;
        for i in 0..self.air.ends.landings.len() {
            let l = self.air.ends.landings[i];
            self.receive(&mut ground, l.at, l.vel, l.units);
        }
        self.share_out(&mut ground);
        self.net.open_woken(world, self.river.as_ref());
        let fed = self.feed(world);
        let stirred = self.flow.tick(&mut self.net, world, &self.air, &self.rain, &fed);
        self.nature += self.flow.nature;
        self.rain.clear();
        self.pour();
        self.settle(&mut ground, stirred);
        self.bodies.leave(&self.net, &self.flow, bodies);
        self.carry(&mut ground, bodies);
        self.share_out(&mut ground);
        self.tend_drains(world, &mut ground);
        if tick.is_multiple_of(TIDY) {
            self.tidy();
        }
        self.stats.moved_last = self.flow.moved;
        self.stats.columns = self.net.stepped();
        self.stats.openings = self.net.live.len();
        self.stats.step_us = t.elapsed().as_micros() as u64;
    }

    /// The ground speeds up by `pull` (m/s² along x and z), and with it all
    /// the banks: the water on it sloshes. None: it is still. `about`: where
    /// somebody is, cells, if not all of the land is there.
    pub(crate) fn shake(&mut self, world: &World, pull: Option<Vec2>, about: Option<IVec3>, tick: u64) {
        let Some(pull) = pull else {
            (self.flow.jolt, self.flow.rough, self.sloshing) = ([0.0; 2], 0.0, None);
            return;
        };
        self.flow.jolt = (-pull * DT as f32).to_array();
        self.flow.rough = ROUGH * (self.net.stepped() as f32 / SLOSHES as f32).max(1.0).powi(3);
        let s = self.sloshing.get_or_insert_with(|| {
            let land = world.snapshot();
            let look = move || to_slosh(open_water(&land), about.map(|p| column_of(p.as_vec3())));
            Sloshing { due: tick + LOOKS_ROUND, found: Some(Task::new(look)), left: vec![] }
        });
        if s.due > tick {
            return;
        }
        if let Some(found) = s.found.take() {
            s.left = found.wait();
            s.left.reverse();
        }
        let some = s.left.split_off(s.left.len().saturating_sub(ROUSED));
        let mut ground = Ground::new(world);
        for (c, y) in some.into_iter().rev() {
            if let Some(n) = self.net.node_at(&mut ground, c, y) {
                self.nature += self.net.wake(n);
            }
        }
    }

    /// What the natural falls that nothing has touched bring down on water
    /// that is stepped. Returns the nodes where some do, or did.
    fn feed(&mut self, world: &World) -> Vec<u32> {
        let fed = self.net.awake(|n, node| (node.natural() && !node.feeds.is_empty()).then_some(n));
        for &n in &fed {
            let node = &self.net.nodes[n as usize];
            let units: i32 = node
                .feeds
                .iter()
                .filter(|(c, v)| Self::untouched(&self.net, world, *c, v))
                .map(|(_, v)| {
                    self.rain.push((n, v.units, v.lands()));
                    v.units
                })
                .sum();
            self.net.nodes[n as usize].vol += units;
            self.nature += i64::from(units);
        }
        fed
    }

    /// What came down joins the water where it did.
    fn receive(&mut self, ground: &mut Ground, at: Vec3, vel: Vec3, units: i32) {
        let Some(n) = landing_node(&mut self.net, ground, at) else {
            self.sinks += i64::from(units);
            return;
        };
        let node = &self.net.nodes[n as usize];
        let vel = [vel.x, vel.z];
        // it comes down as it always has?
        let as_made = |v: &Veil| {
            let made = v.lands();
            (units - v.units).abs() <= v.units / 16 && (vel[0] - made[0]).abs().max((vel[1] - made[1]).abs()) < 2.0 * STIR_MS
        };
        if node.feeds.iter().any(|(_, v)| as_made(v)) {
            if node.endless() {
                self.nature -= i64::from(units);
            } else {
                self.join(n, units, vel);
            }
            return;
        }
        match self.landed.iter_mut().find(|l| l.0 == n) {
            Some((_, sum, v)) => {
                let share = units as f32 / (*sum + units).max(1) as f32;
                (0..2).for_each(|k| v[k] += (vel[k] - v[k]) * share);
                *sum += units;
            }
            None => self.landed.push((n, units, vel)),
        }
    }

    /// `units` go into node `n` at the horizontal speed `vel`.
    fn join(&mut self, n: u32, units: i32, vel: [f32; 2]) {
        self.nature += self.net.wake(n);
        self.net.nodes[n as usize].vol += units;
        self.rain.push((n, units, vel));
    }

    /// What landed goes into the water: no more in a column than the mouth
    /// of a pump lets through, the rest beside it. (In a heap on the one
    /// column it would meet what comes after it the sooner the higher it
    /// stands, and so swallow in a tick what falls in ten.)
    /// Deep water carries it down, and it spreads on its way ([`PLUME`]).
    fn share_out(&mut self, ground: &mut Ground) {
        let mut had: FastMap<u32, i32> = FastMap::default();
        for (n, units, vel) in std::mem::take(&mut self.landed) {
            let mut left = units;
            let mut take = |water: &mut Self, m: u32, most: i32, left: &mut i32| {
                let had = had.entry(m).or_insert(0);
                let part = (*left).min(MOUTH as i32 - *had).min(most).max(0);
                if part > 0 {
                    water.join(m, part, vel);
                    (*had, *left) = (*had + part, *left - part);
                }
            };
            let node = &self.net.nodes[n as usize];
            let at = IVec3::new(node.col.0 * BRICK, node.level as i32, node.col.1 * BRICK);
            // (single drops only make rings)
            let wide = if units > DRIP { (PLUME * node.span.fill(node.level) / BRICK as f32) as usize } else { 0 };
            if wide > 0 {
                // (all columns so many steps from it)
                let plume = self.pool(ground, at, 1 + 2 * wide * (wide + 1));
                let part = units / plume.len().max(1) as i32;
                for m in plume {
                    take(self, m, part, &mut left);
                }
            }
            take(self, n, i32::MAX, &mut left);
            if left > 0 {
                // (as many again may be full already)
                for m in self.pool(ground, at, (2 * left / MOUTH as i32 + 8).min(256) as usize) {
                    take(self, m, i32::MAX, &mut left);
                }
            }
            if left > 0 {
                self.join(n, left, vel);
            }
        }
    }

    /// What went over the lips flies.
    fn pour(&mut self) {
        let mut new = vec![];
        let first = self.air.loose.len();
        for p in self.flow.pours() {
            let lip = self.net.lip(p.edge, p.speed > 0.0);
            let width = self.net.edges[p.edge as usize].gap.width;
            if self.air.pour(lip, p.units, Vec2::new(p.speed, p.down), p.depth, width) {
                new.push(lip);
            }
        }
        // (in an order that no slab number enters)
        self.air.loose[first..].sort_by_key(|s| (s.from.floor().as_ivec3().to_array(), s.dir.as_ivec3().to_array()));
        new.into_iter().for_each(|lip| self.recall(lip));
    }

    /// Does a river fall from this lip? Its sheet looks as that was made for
    /// as long as it is.
    fn recall(&mut self, lip: Lip) {
        let c = if lip.4 > 0 { (lip.0, lip.1) } else { beside((lip.0, lip.1), (usize::from(lip.2), 1)) };
        let made = self.river.iter().flat_map(|r| r.falls(c)).find(|v| v.lip(c) == lip);
        if let Some(s) = self.air.sheets.get_mut(&lip) {
            s.made = made.map(|v| (c, v));
        }
    }

    /// Who wakes and who comes to rest.
    fn settle(&mut self, ground: &mut Ground, stirred: Stirred) {
        let net = &mut self.net;
        for &m in &stirred.wake {
            let far = &mut net.nodes[m as usize];
            let (c, y) = (far.col, far.span.lo);
            if far.state != State::Rim || SIDES.iter().all(|&s| ground.known(beside(c, s), y)) {
                self.nature += net.wake(m);
            } else {
                // the rim stays where the land ends: there is more behind it
                self.nature -= far.counted();
                far.vol = far.made;
            }
        }
        for m in stirred.wake {
            let node = &net.nodes[m as usize];
            if node.awake() {
                let calm = net.ways_on(m).all(|(e, more)| (e.u - more.u0).abs() < QUIET_MS) && (node.at_base() || !node.runs);
                net.nodes[m as usize].calm = calm.into();
            }
        }
        // (none does while the ground shakes)
        let mut resting = if self.sloshing.is_some() { vec![] } else { stirred.rest };
        resting.retain(|&(n, state)| {
            let node = &net.nodes[n as usize];
            let falls = self.river.iter().filter(|_| state == State::Rim && node.runs).flat_map(|r| r.falls(node.col));
            falls.into_iter().all(|v| self.air.as_made(node.col, &v))
        });
        // water comes to rest together: not beside some that still sways
        resting.retain(|&(n, _)| {
            net.ways(n).all(|e| {
                let m = &net.nodes[e.other(n) as usize];
                e.falls || !m.awake() || m.vol == 0 || m.calm >= REST / 2 || m.steady >= STEADY_FOR / 2
            })
        });
        for (n, state) in resting {
            self.nature += net.rest(n, state);
            if state == State::Rim {
                let c = net.nodes[n as usize].col;
                for v in self.river.iter().flat_map(|r| r.falls(c)) {
                    self.nature -= self.air.let_go(c, &v);
                }
            }
        }
    }

    /// Water that hits bodies, and the water they carry.
    fn carry(&mut self, ground: &mut Ground, bodies: &[VoxelBody]) {
        let mass = |units: i32| units as f32 / UNITS_PER_M3 * WATER_DENSITY;
        for c in std::mem::take(&mut self.air.ends.caught) {
            let b = &bodies[c.body];
            let own = b.linvel + b.angvel.cross((c.at - b.com_world()) * VOXEL_M);
            self.bodies.press(b, c.at, (c.vel - own) * (mass(c.units) / DT as f32));
            self.held.entry(b.id).or_default().catch(b, c.cell, c.units);
        }
        if self.held.is_empty() {
            return;
        }
        let mut out = vec![];
        let mut held = std::mem::take(&mut self.held);
        held.retain(|&id, h| {
            let Ok(i) = bodies.binary_search_by_key(&id, |b| b.id) else {
                // the body is gone: its water falls where it was
                let mut left = h.units();
                while left > 0 {
                    let units = left.min(4 * LITRE) as i32;
                    out.push(Drop { pos: h.at, vel: Vec3::ZERO, units, from: 0, age: 0 });
                    left -= i64::from(units);
                }
                return false;
            };
            let b = &bodies[i];
            h.run(b, &mut out);
            let mut given = vec![];
            h.drown(
                b,
                |p| {
                    self.net
                        .find(column_of(p), p.y.floor() as i32)
                        .is_some_and(|n| p.y < self.net.nodes[n as usize].level && self.net.nodes[n as usize].vol > 0)
                },
                |p, units| given.push((p, units)),
            );
            for (p, units) in given {
                self.receive(ground, p, Vec3::ZERO, units);
            }
            let sum = h.units();
            if sum > 0 {
                h.at = b.to_world(h.inside().map(|(p, v)| p * v as f32).sum::<Vec3>() / sum as f32);
                self.bodies.press(b, h.at, Vec3::NEG_Y * (sum as f32 / UNITS_PER_M3 * WATER_DENSITY * G));
            }
            !h.is_empty()
        });
        self.held = held;
        for d in out {
            self.air.drop(d);
        }
    }

    /// Clear away dry columns and natural water that nothing stirs.
    fn tidy(&mut self) {
        let idle: Vec<u32> = self
            .net
            .all()
            .filter(|(_, n)| {
                n.stay() == Stay::NONE
                    && if n.state == State::Rim { n.runs || n.vol == n.made } else { n.state == State::Still && n.vol == 0 && n.shown == n.span.lo }
            })
            .filter(|(_, n)| !n.busy() && self.net.find(n.col, n.span.hi).is_none())
            .map(|(k, _)| k)
            .collect();
        self.drop_nodes(&idle);
    }

    /// The cells to write so that the world shows the water as it is.
    pub fn show(&mut self, world: &World, tick: u64) -> Vec<Patch> {
        let mut out = show::writes(&mut self.net, &mut self.air, world, tick);
        show::clear(&self.net, world, &mut self.stale, &mut out);
        show::falls(&self.net, &mut self.air, self.river.as_ref(), world, tick, &mut out);
        out
    }

    /// What the water hit in the last step.
    pub fn hits(&self) -> &[Hit] {
        &self.air.ends.hits
    }

    // ---- pumps, jets and splashes ----

    /// The columns water at `at` reaches, the nearest first.
    fn pool(&mut self, ground: &mut Ground, at: IVec3, most: usize) -> Vec<u32> {
        let c = (at.x.div_euclid(BRICK), at.z.div_euclid(BRICK));
        let Some(first) = self.net.node_at(ground, c, at.y) else { return vec![] };
        let mut out = vec![first];
        let mut i = 0;
        while i < out.len() && out.len() < most {
            let n = out[i];
            self.net.open(ground, self.river.as_ref(), n);
            let mut next: Vec<u32> = self
                .net
                .ways(n)
                .filter(|e| e.gap.sill as f32 <= self.net.nodes[n as usize].level.max(at.y as f32) + 1.0)
                .map(|e| e.other(n))
                .filter(|m| {
                    !out.contains(m) && (self.net.nodes[*m as usize].span.lo - at.y).abs() < 2 * BRICK
                        || self.net.nodes[*m as usize].vol > 0 && !out.contains(m)
                })
                .collect();
            next.sort_unstable_by_key(|&m| self.net.nodes[m as usize].key());
            out.extend(next);
            i += 1;
        }
        out.truncate(most);
        out
    }

    /// Pump up to `litres` in at the open cell `at`, or out of the water
    /// there. Returns the units moved.
    pub fn pump(&mut self, world: &World, at: IVec3, drain: bool, litres: u16) -> i64 {
        self.catch_up(world);
        let units = i64::from(litres) * LITRE;
        let moved = if drain { self.draw(world, at, units) } else { self.give(world, at, units) };
        *(if drain { &mut self.sinks } else { &mut self.sources }) += moved;
        moved
    }

    /// The columns the mouth of a pump that moves `units` a step takes up.
    fn mouth(&mut self, ground: &mut Ground, at: IVec3, units: i64) -> Vec<u32> {
        self.pool(ground, at, (units / MOUTH).clamp(1, 256) as usize)
    }

    fn give(&mut self, world: &World, at: IVec3, units: i64) -> i64 {
        let mut ground = Ground::new(world);
        let c = (at.x.div_euclid(BRICK), at.z.div_euclid(BRICK));
        let Some(n) = self.net.node_at(&mut ground, c, at.y) else { return 0 };
        let node = &self.net.nodes[n as usize];
        if at.y as f32 > node.level.max(node.span.lo as f32) + flow::LIP {
            // it shoots down from the outlet, as fast as it comes through:
            // let go at rest it would hang there and come down in one lump
            let room = if node.span.hi >= SKY { units } else { i64::from((node.units_to(node.span.hi as f32) - node.vol).max(0)) };
            let given = units.min(room);
            let foot = node.level.max(node.span.lo as f32) as i32;
            let mut out = vec![at];
            for m in self.mouth(&mut ground, at.with_y(foot), given) {
                let mid = |c: i32| c * BRICK + BRICK / 2;
                let col = self.net.nodes[m as usize].col;
                let cell = IVec3::new(mid(col.0), at.y, mid(col.1));
                if m != n && self.net.find(col, at.y) == Some(m) && !blocks_ray(world.material(cell)) {
                    out.push(cell);
                }
            }
            let speed = given as f32 / UNITS_PER_M3 / (out.len() as f32 * flow::DX * flow::DX) / DT as f32;
            let lots = out.len().min(8) as i64;
            for k in 0..lots {
                let pos = out[k as usize * out.len() / lots as usize].as_vec3() + 0.5;
                let units = (given / lots + i64::from(k < given % lots)) as i32;
                self.air.drop(Drop { pos, vel: Vec3::NEG_Y * speed, units, from: 0, age: 0 });
            }
            return given;
        }
        let pool = self.mouth(&mut ground, at, units);
        if pool.is_empty() {
            return 0;
        }
        let share = units / pool.len() as i64;
        let mut given = 0;
        for (i, &n) in pool.iter().enumerate() {
            let node = &mut self.net.nodes[n as usize];
            let part = if i == 0 { units - share * (pool.len() as i64 - 1) } else { share };
            let part = part.min(i64::from(i32::MAX / 4 - node.vol));
            // a closed vessel takes what it has room for
            let part = if node.span.hi >= SKY { part } else { part.min(i64::from((node.units_to(node.span.hi as f32) - node.vol).max(0))) };
            if part <= 0 {
                continue;
            }
            self.nature += self.net.wake(n);
            let node = &mut self.net.nodes[n as usize];
            node.vol += part as i32;
            node.settle();
            given += part;
        }
        given
    }

    fn draw(&mut self, world: &World, at: IVec3, units: i64) -> i64 {
        let mut ground = Ground::new(world);
        let pool: Vec<u32> = self.mouth(&mut ground, at, units).into_iter().filter(|&n| self.net.nodes[n as usize].vol > 0).collect();
        let there: i64 = pool.iter().map(|&n| i64::from(self.net.nodes[n as usize].vol)).sum();
        let want = units.min(there);
        let mut left = want;
        for &n in &pool {
            self.nature += self.net.wake(n);
            let node = &mut self.net.nodes[n as usize];
            let part = ((i64::from(node.vol) * want + there - 1) / there.max(1)).min(left).min(i64::from(node.vol));
            node.vol -= part as i32;
            node.settle();
            left -= part;
        }
        want - left
    }

    /// Move up to `litres` from the water at `from` to the open cell `to`.
    pub fn transfer(&mut self, world: &World, from: IVec3, to: IVec3, litres: u16) -> i64 {
        self.catch_up(world);
        let moved = self.draw(world, from, i64::from(litres) * LITRE);
        let given = self.give(world, to, moved);
        if given < moved {
            // (what the outlet has no room for stays)
            let back = self.give(world, from, moved - given);
            self.sinks += moved - given - back;
        }
        given
    }

    /// A shot of water from `from` (cells) along `direction`.
    pub fn spray(&mut self, world: &World, tick: u64, from: Vec3, direction: Vec3) -> bool {
        let Some(dir) = direction.try_normalize().filter(|_| from.is_finite()) else { return false };
        if blocks_ray(world.material(from.floor().as_ivec3())) {
            return false;
        }
        let side = dir.any_orthonormal_vector();
        let over = dir.cross(side);
        let units = (SPRAY_LITRES * LITRE) as i32 / SPRAY_DROPS;
        let first = crate::rng::hash2(tick as u32, 0, 0x5b1a) as f32 / u32::MAX as f32;
        for k in 0..SPRAY_DROPS {
            // The core of the jet flies as it was aimed. The rest opens
            // around it, evenly, to a hand's width two metres away.
            let share = k as f32 / SPRAY_DROPS as f32;
            let (s, c) = ((first + k as f32 * 0.381_966) * std::f32::consts::TAU).sin_cos();
            let vel = (dir + (side * c + over * s) * (0.05 * share.sqrt())) * SPRAY_SPEED;
            // the shot is as long as the jet goes in a few ticks
            let pos = from + vel * (share * 0.4 * DT as f32 / VOXEL_M);
            self.air.drop(Drop { pos, vel, units, from: 0, age: 0 });
        }
        self.sources += i64::from(units) * i64::from(SPRAY_DROPS);
        true
    }

    /// A body going in at `speed` m/s throws up to `units` out of the water
    /// round its box `lo..hi`.
    pub fn splash(&mut self, tick: u64, lo: Vec3, hi: Vec3, units: i64, speed: f32, id: u64) {
        const JETS: i32 = 12;
        let mid = (lo + hi) * 0.5;
        let half = (hi - lo) * 0.5;
        let each = (units / i64::from(JETS)) as i32;
        for k in 0..JETS {
            let turn = std::f32::consts::TAU * (k as f32 + 0.5) / JETS as f32;
            let out = Vec3::new(turn.cos(), 0.0, turn.sin());
            let reach = (half.x / out.x.abs().max(1e-3)).min(half.z / out.z.abs().max(1e-3)) + 0.5 * BRICK as f32;
            let p = mid + out * reach;
            let Some(n) = self.net.spans(column_of(p)).find(|&n| {
                let n = &self.net.nodes[n as usize];
                n.vol > 0 && n.level > lo.y && n.level < hi.y + BRICK as f32 && n.state == State::Awake
            }) else {
                continue;
            };
            let node = &mut self.net.nodes[n as usize];
            let take = each.min(node.vol / 4);
            if take < PART {
                continue;
            }
            // (it leaves from the surface, not from the dent it leaves there)
            let top = node.level;
            node.vol -= take;
            node.settle();
            let h = crate::rng::hash2(tick as u32 ^ id as u32, k, 0x5b1b);
            let r = 0.7 + 0.6 * (h & 0xFF) as f32 / 255.0;
            let vel = (out * 0.35 + Vec3::Y * 0.75) * speed * r;
            self.air.drop(Drop { pos: Vec3::new(p.x, top + 1.0, p.z), vel, units: take, from: id, age: 0 });
        }
    }

    /// Changes with anything that can change what comes next.
    pub fn state_hash(&self) -> u64 {
        let mix = |h: u64, v: u64| (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
        let mut out = [self.nature, self.sources, self.sinks].iter().fold(7, |h, &v| mix(h, v as u64));
        for (_, n) in self.net.all() {
            // (added up, so in any order)
            let k = [
                n.col.0 as u64,
                n.col.1 as u64,
                n.span.lo as u64,
                n.vol as u64,
                u64::from(n.shut.to_bits()),
                n.shown as u64,
                n.state as u64,
                u64::from(n.calm) | u64::from(n.steady) << 8,
                u64::from(n.lain.to_bits()),
            ];
            out = out.wrapping_add(k.iter().fold(11, |h, &v| mix(h, v)));
        }
        for e in self.net.sorted_edges() {
            let e = &self.net.edges[e as usize];
            out = mix(mix(out, u64::from(e.u.to_bits())), e.q as u64);
        }
        for s in self.air.all() {
            out = s.queue.iter().fold(mix(out, u64::from(s.speed.to_bits())), |h, &v| mix(h, v as u64));
        }
        for d in &self.air.drops {
            out = d.pos.to_array().iter().chain(&d.vel.to_array()).fold(mix(out, d.units as u64), |h, v| mix(h, u64::from(v.to_bits())));
        }
        for (id, h) in &self.held {
            out = h.stored().fold(mix(out, *id), |o, (n, v)| [n.x, n.y, n.z, v].iter().fold(o, |o, &v| mix(o, v as u64)));
        }
        out
    }
}

/// Cells of layer `y` of a brick in both sets.
fn layer_cells(a: &[u64; 8], b: &[u64; 8], y: i32) -> u32 {
    (0..8).map(|z| (a[z] & b[z] & 0xFF << (8 * y)).count_ones()).sum()
}

/// Columns whose water has air beside or under it, and a layer of it.
fn restless(world: &World) -> Vec<(Column, i32)> {
    let mut out = BTreeSet::new();
    let bits = |b: IVec3| -> ([u64; 8], [u64; 8]) {
        let brick = world.brick(b);
        let open = |v: &Brick| v.bits_where(&|_| true).map(|w| !w);
        (brick.map_or([0; 8], |v| v.bits_where(&|m| m == WATER)), brick.map_or([0; 8], open))
    };
    let mut chunks: Vec<IVec3> = world.chunk_coords().collect();
    chunks.sort_unstable_by_key(|c| c.to_array());
    for c in chunks {
        let chunk = world.chunk(c).unwrap();
        for (i, brick) in chunk.bricks().enumerate() {
            if !water_brick(brick) {
                continue;
            }
            let i = i as i32;
            let b = c * BRICKS_PER_AXIS + IVec3::new(i % 4, i / 4 % 4, i / 16);
            let (wet, air) = bits(b);
            let low = 0x0101_0101_0101_0101u64;
            let mut rows = [0u64; 8];
            for z in 0..8 {
                let w = wet[z];
                // inside the brick: beside along x and z, and under
                let x = (air[z] >> 1 & !(low << 7) | air[z] << 1 & !low) & w;
                let zz = (if z > 0 { air[z - 1] } else { 0 } | if z < 7 { air[z + 1] } else { 0 }) & w;
                rows[z] = x | zz | (air[z] << 8 & w);
            }
            for (d, f) in [(IVec3::X, 0), (IVec3::NEG_X, 1), (IVec3::Z, 2), (IVec3::NEG_Z, 3), (IVec3::NEG_Y, 4)] {
                let (_, next) = bits(b + d);
                for z in 0..8 {
                    rows[z] |= match f {
                        0 => wet[z] & (next[z] & low) << 7,
                        1 => wet[z] & next[z] >> 7 & low,
                        2 if z == 7 => wet[7] & next[0],
                        3 if z == 0 => wet[0] & next[7],
                        4 => wet[z] & next[z] >> 56,
                        _ => 0,
                    };
                }
            }
            let any = rows.iter().fold(0, |a, b| a | b);
            if any != 0 {
                out.insert(((b.x, b.z), b.y * BRICK + any.trailing_zeros() as i32 / 8));
            }
        }
    }
    out.into_iter().collect()
}

fn water_brick(b: &Brick) -> bool {
    match b {
        Brick::Empty => false,
        Brick::Uniform(m) => *m == WATER,
        Brick::Packed(p) => p.may_contain(WATER),
        Brick::Mixed(v) => v.contains(&WATER),
    }
}

/// Launch direction for the lower ballistic arc from `from` to `to`
/// (both in world voxels). An unreachable or coincident target has no
/// solution. Water still collides with anything in the way.
pub fn spray_direction(from: Vec3, to: Vec3) -> Option<Vec3> {
    let delta = (to - from) * VOXEL_M;
    let b = SPRAY_SPEED * SPRAY_SPEED - G * delta.y;
    let d2 = delta.length_squared();
    let disc = b * b - G * G * d2;
    if !(d2 > 0. && b > 0. && disc >= 0.) {
        return None;
    }
    // Rationalise the smaller root in t² for targets near the nozzle.
    let time2 = 2. * d2 / (b + disc.sqrt());
    if time2 > 9.0 {
        return None;
    }
    (delta + Vec3::Y * (0.5 * G * time2)).try_normalize()
}

/// The first cell out of a picked face that water can be poured into. It
/// never skips across a wall or reaches further than 10 cm.
pub fn pump_outlet(world: &World, cell: IVec3, normal: IVec3) -> Option<IVec3> {
    let mut ground = Ground::new(world);
    for i in 1..=BRICK {
        let p = cell + normal * i;
        if !world.is_loaded(p) || blocks_ray(world.material(p)) {
            return None;
        }
        let b = brick_of(p);
        if ground.span((b.x, b.z), p.y).is_some() {
            return Some(p);
        }
    }
    None
}
