//! Water in the air: what pours over a lip, and loose drops.
//!
//! A lip pours a sheet. All of it goes the same way, so a sheet is one path
//! and a queue of what is on each tick of it: however tall the fall, a tick
//! costs one step of the queue. What gets in its way (a wheel, a hand
//! basin, a new block) meets the water where the path crosses it.
//!
//! Drops are what leaves on its own: jets, splashes, what runs off a body.

use super::ground::{Column, Ground};
use super::net::Net;
use super::PART;
use crate::body::VoxelBody;
use crate::material::blocks_ray;
use crate::material::ids::{WATER, WATERFALL, WHITEWATER};
use crate::physics::GRAVITY_MS2 as G;
use crate::sim::DT;
use crate::world::{Cells, MaterialId, World, AIR, BRICK, CELLS_PER_BRICK};
use crate::VOXEL_M;
use glam::{IVec3, Vec2, Vec3, Vec3Swizzles};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const STEP: f32 = DT as f32;
/// Longest a sheet falls, ticks.
const LONGEST: usize = 240;
/// A sheet's path is looked for again this often, ticks.
const LOOK_AGAIN: u64 = 12;
/// How high, in cells, the water stands up where a fall comes down on it.
const SWELL: f32 = 2.0;
/// Below this height everything has left the world, cells.
const ABYSS: f32 = crate::physics::KILL_Y_CELLS;

/// Column on the low side, axis, sill and side (-1, 1) of a lip.
pub(crate) type Lip = (i32, i32, u8, i32, i8);

/// A sheet of water pouring over a lip.
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// Middle of the lip's opening, cells, and the way it pours.
    pub from: Vec3,
    pub dir: Vec3,
    /// Speed over the lip, m/s, its width and thickness there, cells.
    pub speed: f32,
    pub width: f32,
    pub depth: f32,
    /// Units on each tick of the way, the newest first.
    pub queue: VecDeque<i32>,
    /// Where it is each tick, cells, from the lip on, and what it comes
    /// down with at the end, m/s.
    pub path: Vec<Vec3>,
    pub vel: Vec3,
    /// What the path was looked for with.
    pub(crate) looked: f32,
    pub(crate) due: u64,
    /// Nearest place on the way where a body took some since the last look.
    pub(crate) cut: u16,
    /// The natural fall it goes on from, off the ledge at this column.
    pub(crate) made: Option<(Column, Veil)>,
    /// What of it is shown, as [`Sheet::now`] had it, and the bricks that
    /// takes.
    pub(crate) view: Option<View>,
    pub(crate) bricks: Vec<IVec3>,
}

/// What a sheet looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum View {
    /// As the natural fall it is.
    Made,
    /// By its speed, m/s, and in cells its depth on the lip, the lanes it
    /// takes up across, and the part of its way where there is water: from
    /// `out.0` to `out.1` past the lip, down to layer `foot` (`lands`: where
    /// it comes down on something).
    Own { speed: f32, depth: i32, lanes: (i32, i32), out: (i32, i32), foot: i32, lands: bool },
}

/// A loose drop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drop {
    /// Cells, and m/s.
    pub pos: Vec3,
    pub vel: Vec3,
    pub units: i32,
    /// The body it left (0: none), which it cannot hit for a moment.
    pub from: u64,
    pub age: u16,
}

/// Water that comes down somewhere in a tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    pub at: Vec3,
    pub vel: Vec3,
    pub units: i32,
}

/// Water falling through the air of one 10 cm column, off a ledge that
/// lets it go along x or z. It keeps the speed it left with, so the sheet
/// is as tall everywhere as it was deep on the ledge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Veil {
    /// Axis it falls along (0: x, 1: z), and which way (-1, 1).
    pub axis: usize,
    pub side: i32,
    /// Columns between this one and the ledge, and between the one it comes
    /// down in and the ledge.
    pub off: i32,
    pub reach: i32,
    /// The lowest open layer on the ledge; the water's speed over it, m/s,
    /// and its depth there, cells.
    pub sill: i32,
    pub speed: f32,
    pub depth: i32,
    /// The layer over the water it comes down on.
    pub foot: i32,
    /// Units a tick.
    pub units: i32,
}

/// Lowest layer of a sheet of water `out` cells from the ledge it left at
/// `speed` m/s, in cells from that ledge.
fn drop_of(out: f32, speed: f32) -> f32 {
    let t = out * VOXEL_M / speed.max(0.05);
    -0.5 * G * t * t / VOXEL_M
}

/// How far out, in cells, a sheet of water `depth` cells deep comes down on
/// water `fall` cells under the ledge it left at `speed` m/s.
pub fn landing(speed: f32, depth: f32, fall: f32) -> f32 {
    let (mut p, mut vel) = (Vec3::new(OUT, above(depth), 0.0), Vec3::X * speed);
    while p.y > -fall {
        p = fly(p, &mut vel);
    }
    p.x
}

/// Where a sheet starts: just past the face of the ledge, in the middle of
/// the water on it.
const OUT: f32 = 0.01;
fn above(depth: f32) -> f32 {
    0.5 * depth.min(BRICK as f32)
}

impl Veil {
    /// The column of the ledge it comes from, for one in column `c`.
    pub(crate) fn ledge(&self, c: Column) -> Column {
        let back = -self.side * (self.off + 1);
        if self.axis == 0 {
            (c.0 + back, c.1)
        } else {
            (c.0, c.1 + back)
        }
    }

    /// The edge it goes over, from its ledge at column `c`.
    pub(crate) fn lip(&self, c: Column) -> Lip {
        let low = match (self.axis, self.side > 0) {
            (_, true) => c,
            (0, _) => (c.0 - 1, c.1),
            _ => (c.0, c.1 - 1),
        };
        (low.0, low.1, self.axis as u8, self.sill, self.side as i8)
    }

    /// The bricks all of the fall takes up, from its ledge at column `c`,
    /// and its part in each.
    fn bricks(&self, c: Column) -> impl Iterator<Item = (IVec3, Veil)> {
        let v = *self;
        (0..=v.reach + FRINGE).flat_map(move |off| {
            let v = Veil { off, ..v };
            let out = v.side * (off + 1);
            let (lo, hi) = v.rows();
            let at = move |by: i32| if v.axis == 0 { IVec3::new(c.0 + out, by, c.1) } else { IVec3::new(c.0, by, c.1 + out) };
            (lo.div_euclid(BRICK)..=(hi - 1).div_euclid(BRICK)).map(move |by| (at(by), v))
        })
    }

    /// Its speed along x and z where it comes down, m/s.
    pub(crate) fn lands(&self) -> [f32; 2] {
        let mut v = [0.0; 2];
        v[self.axis] = self.side as f32 * self.speed;
        v
    }

    fn nappe(&self) -> Nappe {
        Nappe { speed: self.speed, depth: self.depth, sill: self.sill, foot: self.foot, heap: true }
    }

    /// The layers its body takes up in the row of cells `out` from the
    /// column's side towards the ledge, `lo..hi`.
    pub fn layers(&self, out: i32) -> (i32, i32) {
        self.nappe().body(self.off * BRICK + out)
    }

    /// The layers it takes up in the column with its white water, `lo..hi`;
    /// empty where it does not get to.
    pub(crate) fn rows(&self) -> (i32, i32) {
        self.nappe().rows((self.off * BRICK) as f32, ((self.off + 1) * BRICK) as f32)
    }

    /// Its cells in the brick at layer `y0`.
    pub fn bits(&self, y0: i32) -> Falling {
        let mut bits = Falling::default();
        let nappe = self.nappe();
        let from = self.off * BRICK;
        let along = |out: i32| if self.side > 0 { out } else { BRICK - 1 - out };
        for out in 0..BRICK {
            let (lo, hi) = nappe.body(from + out);
            put_bits(&mut bits.body, self.axis, along(out), (0, BRICK), (lo - y0, hi - y0));
        }
        for y in 0..BRICK {
            let (a, b) = nappe.white(y0 + y);
            for out in (a - from).max(0)..(b - from).min(BRICK) {
                put_bits(&mut bits.white, self.axis, along(out), (0, BRICK), (y, y + 1));
            }
        }
        bits
    }

    /// Fill the air it falls through in the cells `d` of the brick at `y0`.
    pub(crate) fn pour(&self, y0: i32, d: &mut [MaterialId; CELLS_PER_BRICK]) {
        for (m, rows) in self.bits(y0).by_material() {
            for (z, mut row) in rows.into_iter().enumerate() {
                while row != 0 {
                    let i = row.trailing_zeros() as usize + z * (BRICK * BRICK) as usize;
                    if d[i] == AIR {
                        d[i] = m;
                    }
                    row &= row - 1;
                }
            }
        }
    }
}

/// Columns past where a fall comes down that its white water gets to.
pub(crate) const FRINGE: i32 = 9;

/// What falling water looks like from the side, in cells, the face of the
/// ledge at 0. The body of it gets thinner as it gets faster. The air that
/// is beaten into it on the way wraps it in white water, the more the
/// further it fell, and heaps that up where it comes down.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nappe {
    /// Over the ledge: m/s, cells, and the lowest open layer there.
    pub speed: f32,
    pub depth: i32,
    pub sill: i32,
    /// The layer it comes down on, and whether that is where it ends.
    pub foot: i32,
    pub heap: bool,
}

impl Nappe {
    /// The layers of its body in the row of cells `x`, `lo..hi`.
    pub(crate) fn body(&self, x: i32) -> (i32, i32) {
        let lo = (self.sill as f32 + drop_of(x as f32 + 0.5, self.speed)).round() as i32;
        (lo.max(self.foot), lo + self.depth.max(2))
    }

    /// The cells white water takes up in layer `y`, `lo..hi`.
    pub(crate) fn white(&self, y: i32) -> (i32, i32) {
        if y < self.foot || y >= self.sill + self.depth {
            return (0, 0);
        }
        // (a thin film keeps together)
        let strong = (self.speed * self.depth as f32 * VOXEL_M / 0.25).min(1.0);
        let out = |fallen: f32| self.speed * (2.0 * fallen / G).sqrt();
        let from = self.sill as f32 + 0.5 * self.depth as f32;
        // all in m
        let fallen = ((from - y as f32 - 0.5) * VOXEL_M).max(0.0);
        let front = strong * (0.25 * (fallen - 0.12)).clamp(0.0, 0.6);
        let back = strong * (0.07 * (fallen - 0.3)).clamp(0.0, 0.15);
        let (mut lo, mut hi) = (out(fallen) - back, out(fallen) + front);
        let fall = (from - self.foot as f32) * VOXEL_M;
        let high = strong * (0.2 * fall).min(0.5);
        let over = (y - self.foot) as f32 * VOXEL_M;
        if self.heap && over < high {
            let wide = (0.35 + high) * (1.0 - over / high).sqrt();
            lo = lo.min(out(fall) - 0.6 * wide);
            hi = hi.max(out(fall) + wide);
        }
        ((lo.max(0.0) / VOXEL_M).round() as i32, (hi / VOXEL_M).round() as i32)
    }

    /// The layers all of it takes up between `a` and `b`, `lo..hi`.
    pub(crate) fn rows(&self, a: f32, b: f32) -> (i32, i32) {
        let (near, far) = (self.body(a as i32), self.body((b.ceil() as i32 - 1).max(a as i32)));
        let body = (far.0, near.1);
        let wet = |y: &i32| {
            let (lo, hi) = self.white(*y);
            hi > lo && (lo as f32) < b && hi as f32 > a
        };
        let all = self.foot..self.sill + self.depth;
        let white = all.clone().find(wet).map_or((i32::MAX, i32::MIN), |lo| (lo, all.rev().find(wet).unwrap_or(lo) + 1));
        if body.1 > body.0 {
            (white.0.min(body.0), white.1.max(body.1))
        } else if white.1 > white.0 {
            white
        } else {
            (0, 0)
        }
    }
}

/// The cells of a brick that water falls through, as bits of x + 8 y by z:
/// its body, and white water.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Falling {
    pub body: [u64; 8],
    pub white: [u64; 8],
}

impl Falling {
    pub(crate) fn add(&mut self, other: &Falling) {
        self.body.iter_mut().zip(other.body).for_each(|(a, b)| *a |= b);
        self.white.iter_mut().zip(other.white).for_each(|(a, b)| *a |= b);
    }

    /// The cells of each material.
    pub(crate) fn by_material(&self) -> [(MaterialId, [u64; 8]); 2] {
        [(WATERFALL, self.body), (WHITEWATER, std::array::from_fn(|z| self.white[z] & !self.body[z]))]
    }
}

/// Set the bits of one row of cells across a fall, `along` its axis, from
/// `lanes.0` to `lanes.1` across it and from layer `rows.0` to `rows.1`.
fn put_bits(bits: &mut [u64; 8], axis: usize, along: i32, lanes: (i32, i32), rows: (i32, i32)) {
    for y in rows.0.max(0)..rows.1.min(BRICK) {
        for k in lanes.0..lanes.1 {
            let (x, z) = if axis == 0 { (along, k) } else { (k, along) };
            bits[z as usize] |= 1 << (x + BRICK * y);
        }
    }
}

/// Water meeting something solid: the terrain (`body` 0) or a body, at a
/// global or body-local cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub body: u64,
    pub cell: IVec3,
}

/// Water caught by a body: into its open cell `cell`, hitting `at` (global
/// cells) with `vel` m/s.
pub(crate) struct Caught {
    pub body: usize,
    pub cell: IVec3,
    pub at: Vec3,
    pub vel: Vec3,
    pub units: i32,
}

/// Where water in the air got to in a tick.
#[derive(Default)]
pub(crate) struct Ends {
    pub landings: Vec<Landing>,
    pub caught: Vec<Caught>,
    pub hits: Vec<Hit>,
    /// Units that left the world.
    pub lost: i64,
}

#[derive(Default)]
pub(crate) struct Air {
    pub sheets: BTreeMap<Lip, Sheet>,
    /// What had left its lip when something came into the way above it.
    pub loose: Vec<Sheet>,
    pub drops: Vec<Drop>,
    pub ends: Ends,
    /// Bricks to look over for falling water that has gone.
    pub stale: Vec<IVec3>,
    /// Bricks in which water stands where some would be seen falling.
    pub sunk: BTreeSet<(i32, i32, i32)>,
}

/// The first thing a point moving from `a` to `b` (cells) meets.
enum Meet {
    Nothing,
    /// The last free point before solid ground, and the solid cell.
    Land(Vec3, IVec3),
}

/// A tick of free fall from `p`: where it ends.
fn fly(p: Vec3, vel: &mut Vec3) -> Vec3 {
    let to = p + (*vel - Vec3::Y * (0.5 * G * STEP)) * (STEP / VOXEL_M);
    vel.y -= G * STEP;
    to
}

fn walk(cells: &mut Cells, a: Vec3, b: Vec3) -> Meet {
    let n = (b - a).abs().max_element().ceil().max(1.0);
    let step = (b - a) / n;
    let mut p = a;
    for _ in 0..n as i32 {
        let q = p + step;
        let c = q.floor().as_ivec3();
        if blocks_ray(cells.material(c)) {
            return Meet::Land(p, c);
        }
        p = q;
    }
    Meet::Nothing
}

/// Where a point moving from `a` to `b` (cells) first meets body `b`: the
/// open cell before it, the solid one and how far along, 0..1.
fn meets(body: &VoxelBody, a: Vec3, b: Vec3) -> Option<(IVec3, IVec3, f32)> {
    let (la, lb) = (body.to_local(a), body.to_local(b));
    let size = body.dims.as_vec3();
    if la.max(lb).cmplt(Vec3::ZERO).any() || la.min(lb).cmpge(size).any() {
        return None;
    }
    let n = (lb - la).abs().max_element().ceil().max(1.0);
    let step = (lb - la) / n;
    let mut last = la.floor().as_ivec3();
    for k in 0..=n as i32 {
        let c = (la + step * k as f32).floor().as_ivec3();
        if (k == 0 || c != last) && c.cmpge(IVec3::ZERO).all() && c.cmplt(body.dims).all() && blocks_ray(body.get(c)) {
            return Some((last, c, k as f32 / n));
        }
        last = c;
    }
    None
}

impl Sheet {
    pub(crate) fn new(from: Vec3, dir: Vec3) -> Self {
        Self {
            from,
            dir,
            speed: 0.0,
            width: 0.0,
            depth: 0.0,
            queue: VecDeque::new(),
            path: vec![],
            vel: Vec3::ZERO,
            looked: f32::NEG_INFINITY,
            due: 0,
            cut: u16::MAX,
            made: None,
            view: None,
            bricks: vec![],
        }
    }

    pub(crate) fn units(&self) -> i64 {
        self.queue.iter().map(|&v| i64::from(v)).sum()
    }

    /// How much falls, m³/s: the mean over what is in the air.
    pub fn flow(&self) -> f32 {
        self.units() as f32 / super::UNITS_PER_M3 / (self.queue.len().max(1) as f32 * STEP)
    }

    /// Follow the sheet from the lip to the ground or the water under it.
    fn look(&mut self, world: &World, net: &Net) {
        self.path.clear();
        let mut cells = Cells::new(world);
        let mut p = self.from;
        let mut vel = self.dir * self.speed;
        self.path.push(p);
        for _ in 0..LONGEST {
            let q = fly(p, &mut vel);
            match walk(&mut cells, p, q) {
                Meet::Nothing => p = q,
                Meet::Land(at, _)
                    if (vel.x != 0.0 || vel.z != 0.0) && {
                        // a wall beside it: down along the wall
                        let below = Vec3::new(at.x, q.y, at.z);
                        matches!(walk(&mut cells, at, below), Meet::Nothing)
                    } =>
                {
                    p = Vec3::new(at.x, q.y, at.z);
                    vel *= Vec3::Y;
                }
                Meet::Land(at, _) => {
                    self.path.push(at);
                    break;
                }
            }
            self.path.push(p);
            let c = column_of(p);
            // Short of where a natural fall came down when it was made, the
            // swell it raises there itself does not catch it.
            let short = self.made.is_some_and(|(ledge, v)| (0..v.reach).any(|off| Veil { off, ..v }.ledge(c) == ledge));
            let q = p + Vec3::Y * if short { SWELL } else { 0.0 };
            if p.y < ABYSS || under(net, c, q) || cells.material(q.floor().as_ivec3()) == WATER {
                break;
            }
        }
        self.vel = vel;
    }

    /// What is past the end of its way now that something came into that fell
    /// the way `was` before: it goes on so.
    fn part(&mut self, was: Vec<Vec3>, vel: Vec3) -> Option<Sheet> {
        let end = self.path.len() - 1;
        // (a pool that rises a little only takes it sooner)
        if self.queue.len() <= end + 3 || was.len() <= end + 3 {
            return None;
        }
        let mut queue = VecDeque::from(vec![0; end]);
        queue.extend(self.queue.split_off(end));
        Some(Sheet { queue, path: was, vel, speed: self.looked, width: self.width, depth: self.depth, looked: self.looked, ..Sheet::new(self.from, self.dir) })
    }

    /// A tick of its way.
    fn fall_on(&mut self, world: &World, bodies: &[VoxelBody], boxes: &[(Vec3, Vec3)], out: &mut Ends) {
        // sheets land where they come down, all that is past the end
        let end = self.path.len() - 1;
        let mut down = 0;
        while self.queue.len() > end {
            down += self.queue.pop_back().unwrap_or(0);
        }
        if down > 0 {
            let at = self.path[end];
            if at.y < ABYSS {
                out.lost += i64::from(down);
            } else {
                out.landings.push(Landing { at, vel: self.vel, units: down });
                let foot = (at + self.vel.normalize_or(Vec3::NEG_Y)).floor().as_ivec3();
                if blocks_ray(world.material(foot)) {
                    out.hits.push(Hit { body: 0, cell: foot });
                }
            }
        }
        // a body in the way
        let (lo, hi) = (self.path[0].min(self.path[end]), self.path[0].max(self.path[end]));
        for (i, b) in bodies.iter().enumerate() {
            if boxes[i].0.cmpgt(hi + 1.0).any() || boxes[i].1.cmplt(lo - 1.0).any() {
                continue;
            }
            for k in 0..self.queue.len().min(end) {
                if self.queue[k] == 0 {
                    continue;
                }
                if let Some((free, solid, t)) = meets(b, self.path[k], self.path[k + 1]) {
                    let vel = self.dir * self.speed - Vec3::Y * (G * STEP * (k as f32 + t));
                    let at = self.path[k].lerp(self.path[k + 1], t);
                    out.caught.push(Caught { body: i, cell: free, at, vel, units: self.queue[k] });
                    out.hits.push(Hit { body: b.id, cell: solid });
                    self.queue[k] = 0;
                    self.cut = self.cut.min(k as u16);
                }
            }
        }
        self.queue.push_front(0);
    }

    /// Is it still as natural fall `v` from the ledge at `c` was made?
    fn is(&self, c: Column, v: &Veil) -> bool {
        let end = column_of(self.path.last().copied().unwrap_or(self.from));
        let lands = Veil { off: v.reach, ..*v }.ledge(end) == c;
        self.cut == u16::MAX && lands && (self.speed - v.speed).abs() < 0.02 * v.speed.max(0.5) && self.queue.len() >= self.path.len()
    }

    /// What it looks like now.
    fn now(&self) -> Option<View> {
        if self.made.is_some_and(|(c, v)| self.is(c, &v)) {
            return Some(View::Made);
        }
        let end = self.path.len().checked_sub(1)?;
        let from = self.queue.iter().position(|&v| v != 0)?;
        let to = self.queue.iter().rposition(|&v| v != 0)?;
        let to = (to + 1).min(end).min(usize::from(self.cut) + 1);
        // (the newest is still on the lip)
        let from = if from <= 1 { 0 } else { from };
        let axis = self.axis();
        let out = |p: Vec3| ((p[axis] - self.from[axis].round()) * self.dir[axis]).max(0.0) as i32;
        let (across, half) = (self.from[2 - axis], (0.5 * self.width).clamp(0.5, 0.5 * BRICK as f32));
        Some(View::Own {
            speed: self.looked,
            depth: (self.depth.round() as i32).max(2),
            lanes: ((across - half).round() as i32, (across + half).round() as i32),
            out: (out(self.path[from]), out(self.path[to])),
            foot: self.path[to].y.round() as i32,
            lands: to == end || to == usize::from(self.cut) + 1,
        })
    }

    /// The axis it pours along, as an index of [`Vec3`] (0 or 2).
    fn axis(&self) -> usize {
        if self.dir.x == 0.0 {
            2
        } else {
            0
        }
    }

    /// The cells it takes up, by brick.
    fn cells(&self, v: &View, into: &mut BTreeMap<(i32, i32, i32), Falling>) {
        let View::Own { speed, depth, lanes, out, foot, lands } = *v else {
            for (b, v) in self.made.iter().flat_map(|(c, v)| v.bricks(*c)) {
                into.entry((b.x, b.y, b.z)).or_default().add(&v.bits(b.y * BRICK));
            }
            return;
        };
        let axis = self.axis();
        let (face, side) = (self.from[axis].round(), self.dir[axis]);
        let nappe = Nappe { speed, depth, sill: (self.from.y - above(self.depth)).round() as i32, foot, heap: lands };
        let row = lanes.0.div_euclid(BRICK);
        let lanes = (lanes.0 - row * BRICK, lanes.1 - row * BRICK);
        let mut put = |x: i32, (lo, hi): (i32, i32), white: bool| {
            let at = (face + side * (x as f32 + 0.5)).floor() as i32;
            let (col, cell) = (at.div_euclid(BRICK), at.rem_euclid(BRICK));
            for by in lo.div_euclid(BRICK)..=(hi - 1).div_euclid(BRICK) {
                let brick = if axis == 0 { (col, by, row) } else { (row, by, col) };
                let bits = into.entry(brick).or_default();
                put_bits(if white { &mut bits.white } else { &mut bits.body }, axis / 2, cell, lanes, (lo - by * BRICK, hi - by * BRICK));
            }
        };
        for x in out.0..=out.1 {
            // (at the end of its way straight down)
            let (lo, hi) = nappe.body(x);
            let lo = if x == out.1 { foot.min(lo) } else { lo };
            if hi > lo {
                put(x, (lo, hi), false);
            }
        }
        for y in foot..nappe.body(out.0).1 {
            let (lo, hi) = nappe.white(y);
            (lo.max(out.0)..hi).for_each(|x| put(x, (y, y + 1), true));
        }
    }
}

/// Is `p` under the surface of water that is stepped, or natural?
fn under(net: &Net, c: Column, p: Vec3) -> bool {
    net.find(c, p.y.floor() as i32).is_some_and(|n| {
        let n = &net.nodes[n as usize];
        n.vol > 0 && p.y <= n.level
    })
}

pub(crate) fn column_of(p: Vec3) -> Column {
    ((p.x.floor() as i32).div_euclid(BRICK), (p.z.floor() as i32).div_euclid(BRICK))
}

impl Air {
    /// Every sheet, also those that no lip pours into any more.
    pub(crate) fn all(&self) -> impl Iterator<Item = &Sheet> {
        self.sheets.values().chain(&self.loose)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.sheets.is_empty() && self.loose.is_empty() && self.drops.is_empty()
    }

    pub(crate) fn units(&self) -> i64 {
        self.all().map(Sheet::units).sum::<i64>() + self.drops.iter().map(|d| i64::from(d.units)).sum::<i64>()
    }

    /// What an edge pours in this tick. Returns whether the sheet is new.
    pub(crate) fn pour(&mut self, lip: Lip, units: i32, speed: f32, depth: f32, width: f32) -> bool {
        let (x, z, axis, sill, side) = lip;
        let half = 0.5 * BRICK as f32;
        let mid = Vec3::new((x * BRICK) as f32 + half, sill as f32, (z * BRICK) as f32 + half);
        let along = if axis == 0 { Vec3::X } else { Vec3::Z };
        let sheet = self.sheets.entry(lip).or_insert_with(|| Sheet::new(mid + along * (half + OUT * f32::from(side)), along * f32::from(side)));
        // the pace of a lip changes slowly: a sheet has one path
        let new = sheet.path.is_empty();
        let ease = |was: f32, now: f32| if new { now } else { was + (now - was) * 0.1 };
        sheet.speed = ease(sheet.speed, speed.abs());
        sheet.depth = ease(sheet.depth, depth);
        sheet.width = width;
        sheet.from.y = sill as f32 + above(sheet.depth);
        match sheet.queue.front_mut() {
            Some(first) => *first += units,
            None => sheet.queue.push_front(units),
        }
        new
    }

    /// Everything falls on by a tick. [`Air::pour`] adds to it afterwards.
    pub(crate) fn step(&mut self, world: &World, net: &Net, bodies: &[VoxelBody], tick: u64) {
        let mut out = std::mem::take(&mut self.ends);
        out.landings.clear();
        out.caught.clear();
        out.hits.clear();
        out.lost = 0;
        let boxes: Vec<(Vec3, Vec3)> = bodies.iter().map(VoxelBody::world_aabb).collect();
        self.sheets.retain(|_, s| {
            if tick >= s.due && s.queue.iter().all(|&v| v == 0) {
                self.stale.append(&mut s.bricks);
                return false;
            }
            if s.path.is_empty() || (s.speed - s.looked).abs() > 0.06 * s.looked.max(0.3) || tick >= s.due {
                s.looked = s.speed;
                s.due = tick + LOOK_AGAIN;
                s.cut = u16::MAX;
                let (was, vel) = (std::mem::take(&mut s.path), s.vel);
                s.look(world, net);
                self.loose.extend(s.part(was, vel));
            }
            s.fall_on(world, bodies, &boxes, &mut out);
            true
        });
        self.loose.retain_mut(|s| {
            s.fall_on(world, bodies, &boxes, &mut out);
            let some = s.queue.iter().any(|&v| v != 0);
            if !some {
                self.stale.append(&mut s.bricks);
            }
            some
        });
        let mut cells = Cells::new(world);
        let Ends { landings, caught, hits, lost } = &mut out;
        self.drops.retain_mut(|d| {
            d.age = d.age.saturating_add(1);
            let to = fly(d.pos, &mut d.vel);
            let (lo, hi) = (d.pos.min(to), d.pos.max(to));
            let mut first: Option<(f32, usize, IVec3, IVec3)> = None;
            for (i, b) in bodies.iter().enumerate() {
                if boxes[i].0.cmpgt(hi).any() || boxes[i].1.cmplt(lo).any() || (b.id == d.from && d.age < 10) {
                    continue;
                }
                if let Some((free, solid, t)) = meets(b, d.pos, to) {
                    if first.is_none_or(|f| t < f.0) {
                        first = Some((t, i, free, solid));
                    }
                }
            }
            let end = first.map_or(to, |f| d.pos.lerp(to, f.0));
            if let Meet::Land(at, cell) = walk(&mut cells, d.pos, end) {
                hits.push(Hit { body: 0, cell });
                let foot = at.floor().as_ivec3() - IVec3::Y;
                if d.vel.xz() != Vec2::ZERO && !blocks_ray(cells.material(foot)) {
                    // against a wall: it runs down it
                    (d.pos, d.vel) = (at, Vec3::Y * d.vel.y.min(0.0));
                    return true;
                }
                landings.push(Landing { at, vel: d.vel, units: d.units });
                return false;
            }
            if let Some((_, i, free, solid)) = first {
                hits.push(Hit { body: bodies[i].id, cell: solid });
                caught.push(Caught { body: i, cell: free, at: end, vel: d.vel, units: d.units });
                return false;
            }
            d.pos = to;
            if to.y < ABYSS || !world.is_loaded(to.floor().as_ivec3()) && !world.open_sky(to.floor().as_ivec3().div_euclid(IVec3::splat(BRICK))) {
                *lost += i64::from(d.units);
                return false;
            }
            let c = to.floor().as_ivec3();
            if under(net, column_of(to), to) || cells.material(c) == WATER {
                landings.push(Landing { at: to, vel: d.vel, units: d.units });
                return false;
            }
            true
        });
        self.ends = out;
    }

    /// Take over the natural fall `v` from the ledge at column `c`, as it is.
    /// Returns the units that are in the air.
    pub(crate) fn take(&mut self, world: &World, net: &Net, c: Column, v: &Veil, tick: u64) -> i64 {
        let lip = v.lip(c);
        if self.sheets.contains_key(&lip) {
            return 0;
        }
        self.pour(lip, v.units, v.speed, v.depth as f32, BRICK as f32);
        let s = self.sheets.get_mut(&lip).unwrap();
        (s.looked, s.due, s.made) = (s.speed, tick + LOOK_AGAIN, Some((c, *v)));
        // It fell all the way until now, whatever has come into it.
        let (mut was, mut vel) = (vec![s.from], s.dir * s.speed);
        while was.last().is_some_and(|p| p.y > v.foot as f32) {
            was.push(fly(was[was.len() - 1], &mut vel));
        }
        s.queue.resize(was.len(), v.units);
        let units = s.units();
        s.look(world, net);
        let rest = s.part(was, vel);
        self.loose.extend(rest);
        // where it was shown
        self.stale.extend(v.bricks(c).map(|(b, _)| b));
        units
    }

    /// Is the sheet from ledge `c` as natural fall `v` was made?
    pub(crate) fn as_made(&self, c: Column, v: &Veil) -> bool {
        self.sheets.get(&v.lip(c)).is_none_or(|s| s.is(c, v))
    }

    /// The natural fall `v` from the ledge at column `c`, that nothing
    /// disturbs any more, goes on as it was made and is no longer worked out.
    /// Returns the units it had in the air.
    pub(crate) fn let_go(&mut self, c: Column, v: &Veil) -> i64 {
        // (it may not have looked as it was made until now)
        self.stale.extend(v.bricks(c).map(|(b, _)| b));
        self.sheets.remove(&v.lip(c)).map_or(0, |mut s| {
            self.stale.append(&mut s.bricks);
            s.units()
        })
    }

    /// The land in brick `b` changed: look again where what falls there goes.
    pub(crate) fn unsettle(&mut self, b: IVec3) {
        for s in self.sheets.values_mut().chain(&mut self.loose).filter(|s| s.bricks.contains(&b)) {
            s.due = 0;
            self.stale.push(b);
        }
    }

    /// The bricks whose falling water looks different from what was last
    /// asked for, with the cells it takes up in them now.
    pub(crate) fn changed(&mut self) -> BTreeMap<(i32, i32, i32), Falling> {
        let mut dirty: BTreeMap<_, Falling> = self.stale.drain(..).map(|b| ((b.x, b.y, b.z), Falling::default())).collect();
        let mut own = BTreeMap::new();
        for s in self.sheets.values_mut().chain(&mut self.loose) {
            let now = s.now();
            // (from a save it has its bricks, but not how it looks in them)
            if now == s.view && (now.is_some() || s.bricks.is_empty()) {
                continue;
            }
            s.view = now;
            dirty.extend(s.bricks.drain(..).map(|b| ((b.x, b.y, b.z), Falling::default())));
            own.clear();
            if let Some(v) = now {
                s.cells(&v, &mut own);
            }
            s.bricks = own.keys().map(|&(x, y, z)| IVec3::new(x, y, z)).collect();
            dirty.extend(own.keys().map(|&b| (b, Falling::default())));
        }
        if dirty.is_empty() {
            return dirty;
        }
        for s in self.sheets.values().chain(&self.loose) {
            let Some(v) = s.view.filter(|_| s.bricks.iter().any(|b| dirty.contains_key(&(b.x, b.y, b.z)))) else { continue };
            own.clear();
            s.cells(&v, &mut own);
            for (b, bits) in &own {
                if let Some(d) = dirty.get_mut(b) {
                    d.add(bits);
                }
            }
        }
        dirty
    }

    /// Let go of loose water. Past a few hundred drops, more of it joins
    /// the ones that are already there from the same place.
    pub(crate) fn drop(&mut self, drop: Drop) {
        const MOST: usize = 768;
        if self.drops.len() >= MOST {
            if let Some(near) = self.drops.iter_mut().rev().take(64).find(|d| d.from == drop.from && d.pos.distance_squared(drop.pos) < 400.0) {
                let (a, b) = (near.units as f32, drop.units as f32);
                near.vel = (near.vel * a + drop.vel * b) / (a + b);
                near.units += drop.units;
                return;
            }
        }
        self.drops.push(drop);
    }
}

/// The free cell nearest under `p` that water can stand on: the column's
/// span at `p`, for what lands there.
pub(crate) fn landing_node(net: &mut Net, ground: &mut Ground, at: Vec3) -> Option<u32> {
    let c = column_of(at);
    let y = at.y.floor() as i32;
    (0..BRICK).find_map(|k| net.node_at(ground, c, y + k))
}

/// Edge of a cube of this much water, cells.
pub fn cube(units: i32) -> f32 {
    (units as f32 / PART as f32).cbrt()
}
