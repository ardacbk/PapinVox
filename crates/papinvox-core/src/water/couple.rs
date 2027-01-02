//! Bodies and water, both ways.
//!
//! A body is felt in 10 cm blocks. What of a block is under the surface
//! lifts the body and takes up room in its column, so the level there rises
//! by what it pushes aside. Across the way the water runs, a block stands
//! in the openings of its column: it holds the water there back, or takes
//! it along, by how much of the opening it covers. The momentum the water
//! loses that way is what the body gets, no more and no less. So a wheel
//! loads the stream that turns it, a gate carries the head behind it, and
//! an oar gets its thrust.

use super::fall::column_of;
use super::flow::{Felt, Flow, FILM};
use super::ground::{Column, Ground};
use super::net::{Net, State, Stay};
use super::{River, PART, UNITS_PER_M3};
use crate::bits::{fold, rows, Bits};
use crate::body::VoxelBody;
use crate::fasthash::FastMap;
use crate::material::ids::WATER;
use crate::physics::{WaterForce, GRAVITY_MS2 as G, WATER_DENSITY, WATER_DRAG};
use crate::sim::DT;
use crate::world::{World, BRICK};
use crate::VOXEL_M;
use glam::{IVec3, Mat3, Vec3};

const STEP: f32 = DT as f32;
/// Most blocks a body is felt in: a bigger one is felt in 20, 40.. cm.
const MOST_BLOCKS: usize = 6000;

/// Most of a column's cross-section a body takes from the water in it. What
/// is left is the pipe the pressure under a hull shows in.
const MOST_SHUT: f32 = 0.7;

/// A block of a body.
#[derive(PartialEq)]
struct Block {
    centre: Vec3,
    extent: Vec3,
    cells: f32,
    /// Lanes it closes along each axis of the body, cells².
    face: Vec3,
}

/// A body as the water feels it.
#[derive(Default)]
struct Hull {
    revision: u64,
    tiles: Vec<Tile>,
    /// How wide its blocks are, once that is asked.
    width: Option<Width>,
    /// What follows is up to date while the body sleeps by still water.
    settled: bool,
    force: WaterForce,
    planes: Vec<Plane>,
    rooms: Vec<Room>,
    holds: Vec<Hold>,
}

/// The room a body takes up in a node, cells and units.
struct Room {
    node: u32,
    foot: f32,
    head: f32,
    units: i32,
}

/// Where the surface of a node cuts through a body: how much of it (m²),
/// the middle of that, cells, and the level it was felt at.
struct Plane {
    node: u32,
    area: f32,
    at: Vec3,
    level: f32,
}

/// A body's hold on the water in an edge.
#[derive(Clone, Copy)]
struct Hold {
    edge: u32,
    grip: f32,
    /// Speed of the body along the edge, m/s, and where, m.
    speed: f32,
    at: Vec3,
    /// Mass of the water it has hold of, kg.
    mass: f32,
}

/// The cells of a layer whose x, or y, has the binary digit k.
const DIGITS: [(u32, u64, u64); 3] =
    [(0, 0xAAAA_AAAA_AAAA_AAAA, 0xFF00_FF00_FF00_FF00), (1, 0xCCCC_CCCC_CCCC_CCCC, 0xFFFF_0000_FFFF_0000), (2, 0xF0F0_F0F0_F0F0_F0F0, 0xFFFF_FFFF_0000_0000)];

/// The cells of a brick from bit x + 8 y by z: how many, the sum of their
/// places, and what they shut along each axis, a bit a lane.
fn weigh(bits: &Bits) -> (u32, IVec3, [u64; 3]) {
    if *bits == [u64::MAX; 8] {
        return (512, IVec3::splat(7 * 256), [u64::MAX; 3]);
    }
    let (mut n, mut sum, mut shut) = (0, IVec3::ZERO, [0; 3]);
    for (z, &w) in bits.iter().enumerate().filter(|(_, &w)| w != 0) {
        let all = w.count_ones();
        n += all;
        sum.z += z as i32 * all as i32;
        // (x and y of all the cells, a binary digit at a time)
        for (k, x, y) in DIGITS {
            sum.x += ((w & x).count_ones() << k) as i32;
            sum.y += ((w & y).count_ones() << k) as i32;
        }
        shut[0] |= rows(w) << (8 * z);
        shut[1] |= fold(w) << (8 * z);
        shut[2] |= w;
    }
    (n, sum, shut)
}

/// Bricks along the side of a tile. A body is looked at by its tiles, and
/// only those by water are felt by their blocks: a felled tree is tens of
/// thousands of bricks, and most of them, or all, are nowhere near any.
const TILE: i32 = 16;

/// A part of a body as big as a tile.
struct Tile {
    /// By its place among the tiles of the body.
    at: IVec3,
    /// Made when it first comes near water.
    blocks: Option<Vec<Block>>,
}

/// The tiles of a body that have cells, in order.
fn tiles(body: &VoxelBody) -> Vec<Tile> {
    let n = (body.cells.extent() + (TILE - 1)) / TILE;
    let mut held = vec![false; n.element_product() as usize];
    for at in body.cells.places().map(|b| b / TILE) {
        held[(at.x + n.x * (at.y + n.y * at.z)) as usize] = true;
    }
    let place = |i: i32| IVec3::new(i % n.x, i / n.x % n.y, i / n.x / n.y);
    (0..).zip(held).filter(|(_, held)| *held).map(|(i, _)| Tile { at: place(i), blocks: None }).collect()
}

/// How wide the blocks of a body are.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Width {
    /// In bricks: a power of two up to [`TILE`], the least that makes no
    /// more than [`MOST_BLOCKS`] of them.
    bricks: i32,
    /// So many bricks have to go before less can do.
    spare: usize,
}

impl Width {
    fn of(body: &VoxelBody) -> Self {
        // (cells were taken out of some)
        if body.cells.places().len() <= MOST_BLOCKS {
            return Self { bricks: 1, spare: usize::MAX };
        }
        let held: Vec<IVec3> = body.cells.masks().map(|(b, _)| b).collect();
        let (mut width, mut spare) = (1, usize::MAX);
        while width < TILE {
            let n = (body.cells.extent() + (width - 1)) / width;
            let mut seen = vec![false; n.element_product() as usize];
            let first = |b: &&IVec3| {
                let at = **b / width;
                !std::mem::replace(&mut seen[(at.x + n.x * (at.y + n.y * at.z)) as usize], true)
            };
            let over = held.iter().filter(first).count().saturating_sub(MOST_BLOCKS);
            if over == 0 {
                break;
            }
            spare = over;
            width *= 2;
        }
        Self { bricks: width, spare }
    }

    /// After so many bricks lost cells, if it is still known.
    fn after(self, lost: usize) -> Option<Self> {
        let spare = if self.spare == usize::MAX { self.spare } else { self.spare.checked_sub(lost).filter(|&s| s > 0)? };
        Some(Self { spare, ..self })
    }
}

/// The blocks, `width` bricks wide, of the tile at `tile`.
fn blocks(body: &VoxelBody, tile: IVec3, width: i32) -> Vec<Block> {
    struct Sum {
        cells: u32,
        middle: Vec3,
        lo: IVec3,
        hi: IVec3,
    }
    let (first, end) = (tile * TILE, ((tile + 1) * TILE).min(body.cells.extent()));
    let n = TILE / width;
    let lanes_each = (width * width) as usize;
    let none = Sum { cells: 0, middle: Vec3::ZERO, lo: IVec3::MAX, hi: IVec3::MIN };
    let mut sums: Vec<Sum> = (0..n * n * n).map(|_| Sum { ..none }).collect();
    let mut shut = vec![0u64; sums.len() * 3 * lanes_each];
    let rows = |z: i32| (first.y..end.y).map(move |y| IVec3::new(first.x, y, z));
    for (b, bits) in (first.z..end.z).flat_map(rows).flat_map(|row| body.cells.masks_along(row, TILE)) {
        let (at, within) = ((b - first) / width, b % width);
        let i = (at.x + n * (at.y + n * at.z)) as usize;
        let (cells, sum, lanes) = weigh(bits);
        let corner = b * BRICK;
        let all = &mut sums[i];
        all.cells += cells;
        all.middle += corner.as_vec3() * cells as f32 + sum.as_vec3();
        let (lo, hi) = crate::bits::span(bits);
        all.lo = all.lo.min(corner + lo);
        all.hi = all.hi.max(corner + hi + 1);
        for (axis, lanes) in lanes.into_iter().enumerate() {
            let part = within[(axis + 1) % 3] + width * within[(axis + 2) % 3];
            shut[(i * 3 + axis) * lanes_each + part as usize] |= lanes;
        }
    }
    let face = |i: usize, axis: usize| shut[(i * 3 + axis) * lanes_each..][..lanes_each].iter().map(|w| w.count_ones()).sum::<u32>() as f32;
    let held = sums.iter().enumerate().filter(|(_, s)| s.cells > 0);
    held.map(|(i, s)| Block {
        centre: s.middle / s.cells as f32 + 0.5,
        extent: (s.hi - s.lo).as_vec3(),
        cells: s.cells as f32,
        face: Vec3::new(face(i, 0), face(i, 1), face(i, 2)),
    })
    .collect()
}

/// Drag of a block at speed `v` through the water, 1/s.
fn drag_rate(v: f32) -> f32 {
    WATER_DRAG + (0.55 * v).min(3.0)
}

/// What the blocks of a body in one column add up to.
#[derive(Default)]
struct Place {
    node: u32,
    foot: f32,
    head: f32,
    /// Cells of the body in the column.
    all: f32,
    /// And under water, and their middle.
    volume: f32,
    at: Vec3,
    face: [f32; 2],
    /// Cells of the surface it cuts, and their middle.
    plane: f32,
    cut: Vec3,
}

#[derive(Default)]
pub(crate) struct Bodies {
    hulls: FastMap<u64, Hull>,
    /// Nodes with room taken up in them.
    taken: Vec<u32>,
    held: Vec<u32>,
    pub forces: FastMap<u64, WaterForce>,
}

impl Bodies {
    /// Find the nodes with room taken up in them, after loading.
    pub(crate) fn recall(&mut self, net: &Net) {
        self.taken = net.all().filter(|(_, n)| n.stay() != Stay::NONE).map(|(k, _)| k).collect();
    }

    /// Slab numbers are out of date after nodes were removed.
    pub(crate) fn unsettle(&mut self) {
        for h in self.hulls.values_mut() {
            h.planes.clear();
            h.rooms.clear();
            h.holds.clear();
            h.settled = false;
        }
    }

    /// Before the step: find the water round every body, take up room in it
    /// and take hold of it. Returns what natural water was woken, units.
    pub(crate) fn enter(&mut self, net: &mut Net, world: &World, river: Option<&River>, bodies: &[VoxelBody]) -> i64 {
        let mut woken = 0;
        for e in self.held.drain(..) {
            if (e as usize) < net.edges.len() {
                net.change(e, |e| (e.grip, e.haul) = (0.0, 0.0));
            }
        }
        if self.hulls.len() > bodies.len() {
            self.hulls.retain(|id, _| bodies.binary_search_by_key(id, |b| b.id).is_ok());
        }
        let mut ground = Ground::new(world);
        for b in bodies {
            let hull = self.hulls.entry(b.id).or_default();
            let changed = hull.revision != b.revision || hull.tiles.is_empty();
            if changed {
                hull.follow(b);
            }
            let near = near(net, world, b, &hull.tiles);
            if near.is_empty() {
                hull.let_go();
                continue;
            }
            let busy = !b.sleeping || changed || stirred(net, b);
            if busy || !hull.settled {
                woken += hull.feel(net, &mut ground, river, b, &near);
            }
            hull.settled = !busy;
        }
        // the room they take up, all of them together
        let mut rooms: FastMap<u32, Room> = FastMap::default();
        for hull in self.hulls.values() {
            for r in &hull.rooms {
                let all = rooms.entry(r.node).or_insert(Room { node: r.node, foot: r.foot, head: r.head, units: 0 });
                (all.foot, all.head, all.units) = (all.foot.min(r.foot), all.head.max(r.head), all.units + r.units);
            }
        }
        for n in self.taken.drain(..).filter(|n| !rooms.contains_key(n)) {
            let node = &mut net.nodes[n as usize];
            node.crowd(Stay::NONE);
            woken += net.wake(n);
            net.nodes[n as usize].settle();
        }
        for (&n, r) in &rooms {
            let node = &mut net.nodes[n as usize];
            let shut = r.units as f32 / ((r.head - r.foot).max(1.0) * node.layer() as f32);
            node.crowd(Stay { foot: r.foot, head: r.head.max(r.foot + 1.0), shut: shut.min(MOST_SHUT) });
            node.settle();
            self.taken.push(n);
        }
        for b in bodies {
            for h in &self.hulls[&b.id].holds {
                net.change(h.edge, |e| {
                    e.haul = (e.haul * e.grip + h.speed * h.grip) / (e.grip + h.grip);
                    e.grip += h.grip;
                });
                self.held.push(h.edge);
            }
        }
        woken
    }

    /// After the step: the momentum the water lost to each body.
    pub(crate) fn leave(&mut self, net: &Net, flow: &Flow, bodies: &[VoxelBody]) {
        self.forces.clear();
        for b in bodies {
            let hull = &self.hulls[&b.id];
            let mut f = hull.force;
            let com = b.com_world() * VOXEL_M;
            // The surface has moved on since the body was felt. Were its
            // lift to come late, the body would bob ever higher.
            for p in &hull.planes {
                let lift = Vec3::Y * (WATER_DENSITY * G * p.area * (net.nodes[p.node as usize].level - p.level) * VOXEL_M);
                f.force += lift;
                f.torque += (p.at * VOXEL_M - com).cross(lift);
            }
            // Water heavier than the body it has to follow could throw it
            // back and forth from step to step: what is in an edge weighs
            // more than a twig in it, and what flows past and is turned aside
            // does so again. So what the water gives by its speed, its own or
            // that of what comes and goes, counts for no more than the body
            // can take up. The head that stands against it counts in full.
            let turn = Mat3::from_quat(b.rot);
            let ease = (turn * b.mass.inertia * turn.transpose()).inverse();
            let give = |h: &Hold| {
                let r = (h.at - com).cross(if net.edges[h.edge as usize].axis() == 0 { Vec3::X } else { Vec3::Z });
                1.0 / b.mass.mass_kg + r.dot(ease * r)
            };
            // (water that rests runs by a body at rest as it did, and all of
            // it stands against that)
            let of = |h: &Hold| {
                let (e, more) = (&net.edges[h.edge as usize], net.more(h.edge));
                let rests = || Felt { speed: e.u, stands: (1.0 + more.grip) * (e.u - more.haul), turns: 1.0 };
                flow.felt(h.edge).or_else(|| (!e.live()).then(rests))
            };
            let holds: Vec<(&Hold, Felt)> = hull.holds.iter().filter_map(|h| Some((h, of(h)?))).collect();
            let follow: f32 = holds.iter().map(|(h, felt)| h.mass * h.grip * felt.turns / (felt.turns + h.grip) * give(h)).sum();
            let share = (0.5 / follow.max(1e-6)).min(1.0);
            for (h, felt) in holds {
                let (e, more) = (&net.edges[h.edge as usize], net.more(h.edge));
                // What several holds take from the same water is shared out
                // by their grip. It is no rod between them: were each to get
                // its own speed's part, two sides of a body that turns would
                // throw it about.
                let all = h.mass * h.grip * (felt.speed - more.haul);
                // (what it lets through does not stand against it)
                let stands = h.mass * h.grip / (felt.turns + more.grip.max(h.grip)) * felt.stands;
                let push = (stands + share * (all - stands)) / STEP;
                let push = if e.axis() == 0 { Vec3::X } else { Vec3::Z } * push;
                f.force += push;
                f.torque += (h.at - com).cross(push);
            }
            if f != WaterForce::default() {
                self.forces.insert(b.id, f);
            }
        }
    }

    /// Weight or impact on a body: `force` N at `at` (cells).
    pub(crate) fn press(&mut self, b: &VoxelBody, at: Vec3, force: Vec3) {
        let f = self.forces.entry(b.id).or_default();
        f.force += force;
        f.torque += ((at - b.com_world()) * VOXEL_M).cross(force);
    }
}

/// The tiles of a body, by their number, that there may be water at, or a
/// node over or under. (The others have nothing to feel.)
fn near(net: &Net, world: &World, b: &VoxelBody, tiles: &[Tile]) -> Vec<usize> {
    let side = TILE * BRICK;
    // a block is looked at from half its height under its middle, which can
    // be some way out of the tile
    let out = if b.cells.places().len() <= MOST_BLOCKS { BRICK } else { side };
    let turn = Mat3::from_quat(b.rot);
    let near = |t: &Tile| {
        let (lo, hi) = ((t.at * side).as_vec3(), ((t.at + 1) * side).min(b.dims).as_vec3());
        let half = 0.5 * (hi - lo);
        let half = turn.x_axis.abs() * half.x + turn.y_axis.abs() * half.y + turn.z_axis.abs() * half.z;
        let middle = b.to_world(0.5 * (lo + hi));
        let (lo, hi) = (middle - half - 1.0, middle + half + 1.0);
        !net.none_in(column_of(lo), column_of(hi)) || world.may_be_wet(lo.floor().as_ivec3() - IVec3::Y * out, hi.floor().as_ivec3())
    };
    (0..tiles.len()).filter(|&i| near(&tiles[i])).collect()
}

/// Is there water being stepped under or in the body's box?
fn stirred(net: &Net, b: &VoxelBody) -> bool {
    let (lo, hi) = b.world_aabb();
    let (a, z) = (column_of(lo), column_of(hi));
    let near = |n: u32| {
        let n = &net.nodes[n as usize];
        n.state == State::Awake && n.level >= lo.y && (n.span.lo as f32) < hi.y
    };
    let columns = i64::from(z.0 - a.0 + 1) * i64::from(z.1 - a.1 + 1);
    if columns < net.stepped() as i64 {
        (a.0..=z.0).any(|x| (a.1..=z.1).any(|k| net.spans((x, k)).any(near)))
    } else {
        let within = |c: Column| (a.0..=z.0).contains(&c.0) && (a.1..=z.1).contains(&c.1);
        !net.awake(|n, node| (within(node.col) && near(n)).then_some(())).is_empty()
    }
}

impl Hull {
    /// The body has another shape now.
    fn follow(&mut self, b: &VoxelBody) {
        if let Some(bricks) = b.shed_since(self.revision).filter(|_| !self.tiles.is_empty()) {
            // the leaves of a felled tree go tick by tick, some everywhere
            let gone: std::collections::BTreeSet<[i32; 3]> = bricks.iter().map(|b| (b / TILE).to_array()).collect();
            let width = self.width.and_then(|w| w.after(bricks.len()));
            for t in &mut self.tiles {
                if width.is_none() || gone.contains(&t.at.to_array()) {
                    t.blocks = None;
                }
            }
            self.width = width;
        } else {
            (self.tiles, self.width) = (tiles(b), None);
        }
        self.revision = b.revision;
    }

    /// It feels no water.
    fn let_go(&mut self) {
        self.planes.clear();
        self.rooms.clear();
        self.holds.clear();
        self.force = WaterForce::default();
        self.settled = false;
    }

    /// Feel the water at these tiles of the body.
    fn feel(&mut self, net: &mut Net, ground: &mut Ground, river: Option<&River>, b: &VoxelBody, near: &[usize]) -> i64 {
        let mut woken = 0;
        self.let_go();
        let wide = self.width.get_or_insert_with(|| Width::of(b)).bricks;
        for &i in near {
            let tile = &mut self.tiles[i];
            tile.blocks.get_or_insert_with(|| blocks(b, tile.at, wide));
        }
        let turn = Mat3::from_quat(b.rot);
        let up = turn.row(1).abs();
        let sides = [turn.row(0).abs(), turn.row(2).abs()];
        let com = b.com_world();
        let volume = b.solid as f32 * VOXEL_M.powi(3);
        let mut places: Vec<Place> = vec![];
        let mut known: FastMap<u32, usize> = FastMap::default();
        let mut moment = Vec3::ZERO;
        // no block may be slowed by more than a third of its speed a step,
        // however light the body
        let most = b.mass.mass_kg / (3.0 * STEP * WATER_DENSITY * volume.max(1e-9));
        let world = ground.world();
        let wet = |x: f32, y: f32, z: f32| {
            let cell = Vec3::new(x, y, z).floor().as_ivec3();
            world.may_be_wet(cell, cell) && world.material(cell) == WATER
        };
        for block in near.iter().filter_map(|&i| self.tiles[i].blocks.as_ref()).flatten() {
            let p = b.to_world(block.centre);
            let tall = up.dot(block.extent);
            let c = column_of(p);
            let foot = (p.y - 0.5 * tall).floor() as i32;
            let node = match net.find(c, p.y.floor() as i32).or_else(|| net.find(c, foot)) {
                Some(n) => n,
                None => {
                    let Some(y) = [p.y, p.y - 0.5 * tall].into_iter().find(|&y| wet(p.x, y, p.z)) else { continue };
                    let Some(n) = net.node_at(ground, c, y.floor() as i32) else { continue };
                    n
                }
            };
            let level = net.nodes[node as usize].level;
            let fill = ((level - (p.y - 0.5 * tall)) / tall).clamp(0.0, 1.0);
            if net.nodes[node as usize].vol == 0 {
                continue;
            }
            let i = *known.entry(node).or_insert_with(|| {
                places.push(Place { node, foot: f32::MAX, head: f32::MIN, ..Default::default() });
                places.len() - 1
            });
            let place = &mut places[i];
            place.foot = place.foot.min(p.y - 0.5 * tall);
            place.head = place.head.max(p.y + 0.5 * tall);
            place.all += block.cells;
            if fill == 0.0 {
                continue;
            }
            if net.nodes[node as usize].state != State::Awake && !b.sleeping {
                woken += net.wake(node);
                net.open(ground, river, node);
            }
            let cells = block.cells * fill;
            let dv = cells * VOXEL_M.powi(3);
            // what is under water is felt at its own middle
            let at = p - Vec3::Y * 0.5 * tall * (1.0 - fill);
            let arm = (at - com) * VOXEL_M;
            let vel = b.linvel + b.angvel.cross(arm);
            // At a waterline a little sinking changes much of the lift of a
            // thin board: heave and roll are damped at that spring's pace.
            let bob = if fill < 1.0 { (G / (tall * VOXEL_M)).sqrt() } else { 0.0 };
            let rate = (drag_rate(vel.y.abs()) + bob).min(most.max(WATER_DRAG));
            let lift = Vec3::Y * (WATER_DENSITY * dv * (G - rate * vel.y));
            self.force.force += lift;
            self.force.torque += arm.cross(lift);
            self.force.submerged += dv;
            moment += at * VOXEL_M * dv;
            let place = &mut places[i];
            if fill < 1.0 {
                let plane = block.cells / tall;
                place.plane += plane;
                place.cut += at * plane;
            }
            place.volume += cells;
            place.at += at * cells;
            place.face[0] += sides[0].dot(block.face) * fill;
            place.face[1] += sides[1].dot(block.face) * fill;
        }
        if self.force.submerged > 0.0 {
            self.force.centre = moment / self.force.submerged;
            self.force.fraction = self.force.submerged / volume;
        }
        for place in places.iter().filter(|p| p.volume > 0.0) {
            if place.plane > 0.0 {
                let (area, at) = (place.plane * VOXEL_M * VOXEL_M, place.cut / place.plane);
                self.planes.push(Plane { node: place.node, area, at, level: net.nodes[place.node as usize].level });
            }
            self.rooms.push(Room { node: place.node, foot: place.foot, head: place.head, units: (place.all * PART as f32) as i32 });
            let at = place.at / place.volume;
            let vel = b.linvel + b.angvel.cross((at - com) * VOXEL_M);
            let node = &net.nodes[place.node as usize];
            for axis in 0..2 {
                let speed = if axis == 0 { vel.x } else { vel.z };
                let ways = node.links.iter().filter(|l| net.edges[l.edge()].axis() == axis);
                let n = ways.clone().fold([0, 0], |mut n, l| {
                    n[l.end()] += 1;
                    n
                });
                let part = if n[0] > 0 && n[1] > 0 { 0.5 } else { 1.0 };
                for l in ways {
                    let edge = &net.edges[l.edge()];
                    let sill = edge.gap.sill as f32;
                    let (ha, hb) = (net.nodes[edge.a as usize].level - sill, net.nodes[edge.b as usize].level - sill);
                    let open = (edge.gap.top - edge.gap.sill) as f32;
                    let depth = ha.max(hb).min(open);
                    if depth <= FILM {
                        continue;
                    }
                    // (as much as the flow step takes to be in the edge)
                    let own = (0.5 * (ha.max(0.0) + hb.max(0.0))).clamp(0.5, open) * edge.gap.width * (BRICK * PART) as f32;
                    let closed = (place.face[axis] / (depth * edge.gap.width)).min(0.995);
                    let past = (edge.u - speed).abs();
                    // the head lost in getting round it, and its skin
                    let loss = (closed / (1.0 - closed)).powi(2) * past.max(0.02) / (2.0 * BRICK as f32 * VOXEL_M);
                    let skin = drag_rate(past) * (place.volume * PART as f32 / own).min(1.0);
                    let grip = (loss + skin) * STEP * part;
                    self.holds.push(Hold { edge: l.edge() as u32, grip, speed, at: at * VOXEL_M, mass: own / UNITS_PER_M3 * WATER_DENSITY });
                }
            }
        }
        woken
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every block of a body, small or wide, weighs and shuts what its cells
    /// do, one by one.
    #[test]
    fn blocks_add_up_to_their_cells() {
        // (over 6000 bricks: felt in 20 cm)
        for (dims, wide) in [(IVec3::new(37, 21, 30), BRICK), (IVec3::new(200, 130, 220), 2 * BRICK)] {
            let solid = |c: IVec3| (c.x * 7 + c.y * 3 + c.z * 5) % 11 < 2 && c.x + c.z > 9;
            let mut cells = vec![];
            for i in 0..dims.element_product() {
                let c = IVec3::new(i % dims.x, i / dims.x % dims.y, i / dims.x / dims.y);
                if solid(c) {
                    cells.push((c, crate::material::ids::PLANKS));
                }
            }
            let body = VoxelBody::from_local(1, dims, &cells, Vec3::ZERO, glam::Quat::IDENTITY);
            let mut all: std::collections::BTreeMap<[i32; 3], Vec<IVec3>> = Default::default();
            cells.iter().for_each(|(c, _)| all.entry((*c / wide).to_array()).or_default().push(*c));
            let width = Width::of(&body).bricks;
            assert_eq!(width * BRICK, wide);
            let blocks: Vec<Block> = tiles(&body).iter().flat_map(|t| blocks(&body, t.at, width)).collect();
            assert_eq!(blocks.len(), all.len());
            for b in &blocks {
                let cells = &all[&(b.centre.as_ivec3() / wide).to_array()];
                let n = cells.len() as f32;
                assert_eq!(b.cells, n);
                let middle = cells.iter().map(|c| c.as_vec3() + 0.5).sum::<Vec3>() / n;
                assert!(b.centre.distance(middle) < 0.01, "{} and {middle}", b.centre);
                let (lo, hi) = cells.iter().fold((IVec3::MAX, IVec3::MIN), |(lo, hi), &c| (lo.min(c), hi.max(c)));
                assert_eq!(b.extent, (hi - lo + 1).as_vec3());
                for axis in 0..3 {
                    let lanes: std::collections::BTreeSet<_> = cells.iter().map(|c| (c[(axis + 1) % 3], c[(axis + 2) % 3])).collect();
                    assert_eq!(b.face[axis], lanes.len() as f32, "axis {axis}");
                }
            }
        }
    }

    /// A hull that follows a tree as it sheds is that of the tree as it is:
    /// a saved world that goes on has only that.
    #[test]
    fn a_hull_follows_what_a_tree_sheds() {
        let dims = IVec3::new(30, 38, 30) * BRICK;
        let mut cells = vec![];
        for b in 0..30 * 38 * 30 {
            let b = IVec3::new(b % 30, b / 30 % 38, b / 30 / 38);
            let wood = b.x == 15 && b.z == 15;
            // (enough that they are felt in 20 cm, and then no longer)
            if wood || (b.x + b.y + b.z) % 2 == 0 {
                let m = if wood { crate::material::ids::LOG } else { crate::material::ids::LEAVES };
                cells.extend((0..8).map(|i| (b * BRICK + IVec3::new(i, i / 2, 7 - i), m)));
            }
        }
        let mut body = VoxelBody::from_local(1, dims, &cells, Vec3::ZERO, glam::Quat::IDENTITY);
        let mut hull = Hull::default();
        let mut widths = vec![];
        for step in 0..=50 {
            hull.follow(&body);
            let fresh = Width::of(&body);
            let wide = *hull.width.get_or_insert(fresh);
            assert_eq!(wide.bricks, fresh.bricks, "after {step}");
            assert!(wide.spare <= fresh.spare);
            widths.push(wide.bricks);
            for t in &mut hull.tiles {
                let as_is = blocks(&body, t.at, fresh.bricks);
                let kept = t.blocks.get_or_insert_with(|| blocks(&body, t.at, wide.bricks));
                assert!(*kept == as_is, "after {step}, tile {}", t.at);
            }
            body.lose_leaves(|b| crate::rng::hash2(b.x as u32, b.y, b.z) % 50 == step);
        }
        widths.dedup();
        assert_eq!(widths, [2, 1]);
    }

    #[test]
    fn drag_grows_with_the_speed_up_to_a_bound() {
        assert_eq!(drag_rate(0.0), WATER_DRAG);
        assert!(drag_rate(4.0) > drag_rate(1.0));
        assert_eq!(drag_rate(100.0), WATER_DRAG + 3.0);
    }
}
