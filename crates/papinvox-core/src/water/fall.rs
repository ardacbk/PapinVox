//! Water in the air: what pours over a lip, and loose drops.
//!
//! A lip pours a sheet. All of it goes the same way, so a sheet is one path
//! and a queue of what is on each tick of it: however tall the fall, a tick
//! costs one step of the queue. What gets in its way (a wheel, a hand
//! basin, a new block) meets the water where the path crosses it.
//!
//! Drops are what leaves on its own: jets, splashes, what runs off a body.

use super::ground::{lanes, layers, Column, Ground};
use super::net::Net;
use super::show::ripples_now;
use super::PART;
use crate::body::VoxelBody;
use crate::fasthash::{FastMap, FastSet};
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
    /// And downwards, m/s: what comes out of a hole under water is pressed
    /// through it. 0: it goes over the lip.
    pub down: f32,
    pub width: f32,
    pub depth: f32,
    /// Units on each tick of the way, the newest first.
    pub queue: VecDeque<i32>,
    /// Where it is each tick, cells, from the lip on, and what it comes
    /// down with at the end, m/s.
    pub path: Vec<Vec3>,
    pub vel: Vec3,
    /// The speeds the path was looked for with, along and down.
    pub(crate) looked: Vec2,
    pub(crate) due: u64,
    /// Nearest place on the way where a body took some since the last look.
    pub(crate) cut: u16,
    /// The natural fall it goes on from, off the ledge at this column.
    pub(crate) made: Option<(Column, Veil)>,
    /// What of it is shown, as [`Sheet::now`] had it, and the cells that
    /// takes up, brick by brick in order.
    pub(crate) view: Option<View>,
    pub(crate) shown: Vec<(IVec3, Falling)>,
}

/// What a sheet looks like.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum View {
    /// As the natural fall it is.
    Made,
    /// By its speed along and down, m/s, and in cells its depth on the lip,
    /// the lanes it takes up across, and the parts of its way where there is
    /// water.
    Own { speed: Vec2, depth: i32, lanes: (i32, i32), runs: Vec<Run> },
}

/// Water that follows on without a gap on the way of a sheet: from `out.0`
/// to `out.1` cells past the lip and in the layers `rows.0..rows.1`
/// (`lands`: it ends where it comes down on something).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Run {
    pub out: (i32, i32),
    pub rows: (i32, i32),
    pub lands: bool,
}

impl View {
    /// Is `next` no more than a ripple away: nothing of it moves by more
    /// than a cell, or a 16th of its depth where it is deep?
    fn ripples(&self, next: &View) -> bool {
        let near = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs() <= 1 && (a.1 - b.1).abs() <= 1;
        match (self, next) {
            (Self::Own { depth, lanes, runs, .. }, Self::Own { depth: d, lanes: l, runs: r, .. }) => {
                let same = |(a, b): (&Run, &Run)| a.lands == b.lands && near(a.out, b.out) && near(a.rows, b.rows);
                (depth - d).abs() <= (depth / 16).max(1) && near(*lanes, *l) && runs.len() == r.len() && runs.iter().zip(r).all(same)
            }
            _ => false,
        }
    }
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
/// `speed` m/s, and `down` m/s downwards, in cells from that ledge.
fn drop_of(out: f32, speed: f32, down: f32) -> f32 {
    let t = out * VOXEL_M / speed.max(0.05);
    -(down * t + 0.5 * G * t * t) / VOXEL_M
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
        Nappe { speed: self.speed, down: 0.0, depth: self.depth, sill: self.sill, foot: self.foot, heap: true }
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
        let nappe = self.nappe();
        Falling::fill(self.axis, self.side, self.off * BRICK, y0, (0, BRICK), |x| nappe.body(x), |y| nappe.white(y))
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
    /// Over the ledge: m/s along and down (then it comes from under it),
    /// cells, and the lowest open layer there.
    pub speed: f32,
    pub down: f32,
    pub depth: i32,
    pub sill: i32,
    /// The layer it comes down on, and whether that is where it ends.
    pub foot: i32,
    pub heap: bool,
}

impl Nappe {
    /// The layers of its body in the row of cells `x`, `lo..hi`.
    pub(crate) fn body(&self, x: i32) -> (i32, i32) {
        let lo = (self.sill as f32 + drop_of(x as f32 + 0.5, self.speed, self.down)).round() as i32;
        let hi = lo + self.depth.max(2);
        (lo.max(self.foot), if self.down > 0.0 { hi.min(self.sill) } else { hi })
    }

    /// The layer over all of it, and where the fall of it is counted from.
    fn top(&self) -> (i32, f32) {
        if self.down > 0.0 {
            (self.sill, self.sill as f32)
        } else {
            (self.sill + self.depth, self.sill as f32 + 0.5 * self.depth as f32)
        }
    }

    /// How far out it is when it has fallen so far, m.
    fn out(&self, fallen: f32) -> f32 {
        if self.down > 0.0 {
            self.speed * ((self.down * self.down + 2.0 * G * fallen).sqrt() - self.down) / G
        } else {
            self.speed * (2.0 * fallen / G).sqrt()
        }
    }

    /// The cells white water takes up in layer `y`, `lo..hi`.
    pub(crate) fn white(&self, y: i32) -> (i32, i32) {
        let (top, from) = self.top();
        if y < self.foot || y >= top {
            return (0, 0);
        }
        // (a thin film keeps together)
        let strong = (self.speed * self.depth as f32 * VOXEL_M / 0.25).min(1.0);
        // all in m
        let fallen = ((from - y as f32 - 0.5) * VOXEL_M).max(0.0);
        let front = strong * (0.25 * (fallen - 0.12)).clamp(0.0, 0.6);
        let back = strong * (0.07 * (fallen - 0.3)).clamp(0.0, 0.15);
        let (mut lo, mut hi) = (self.out(fallen) - back, self.out(fallen) + front);
        let fall = (from - self.foot as f32) * VOXEL_M;
        let high = strong * (0.2 * fall).min(0.5);
        let over = (y - self.foot) as f32 * VOXEL_M;
        if self.heap && over < high {
            let wide = (0.35 + high) * (1.0 - over / high).sqrt();
            lo = lo.min(self.out(fall) - 0.6 * wide);
            hi = hi.max(self.out(fall) + wide);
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
        let all = self.foot..self.top().0;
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
    /// Its cells in the brick from `out` past the ledge on and from layer
    /// `y0` up, in the lanes `across`: the layers of the body by how far out
    /// it is, and how far out the white water is by the layer.
    fn fill(axis: usize, side: i32, out: i32, y0: i32, across: (i32, i32), body: impl Fn(i32) -> (i32, i32), white: impl Fn(i32) -> (i32, i32)) -> Self {
        let mut bits = Self::default();
        let mut put = |white: bool, (a, b): (i32, i32), rows: u64| {
            if a >= b || rows == 0 {
                return;
            }
            let along = if side > 0 { (a, b) } else { (BRICK - b, BRICK - a) };
            let (x, z) = if axis == 0 { (along, across) } else { (across, along) };
            let bits = if white { &mut bits.white } else { &mut bits.body };
            bits[z.0 as usize..z.1 as usize].iter_mut().for_each(|w| *w |= rows & lanes(x.0, x.1));
        };
        for k in 0..BRICK {
            let (lo, hi) = body(out + k);
            put(false, (k, k + 1), layers(lo - y0, hi - y0));
            let (a, b) = white(y0 + k);
            put(true, ((a - out).max(0), (b - out).min(BRICK)), layers(k, k + 1));
        }
        bits
    }

    pub(crate) fn add(&mut self, other: &Falling) {
        self.body.iter_mut().zip(other.body).for_each(|(a, b)| *a |= b);
        self.white.iter_mut().zip(other.white).for_each(|(a, b)| *a |= b);
    }

    /// The cells of each material.
    pub(crate) fn by_material(&self) -> [(MaterialId, [u64; 8]); 2] {
        [(WATERFALL, self.body), (WHITEWATER, std::array::from_fn(|z| self.white[z] & !self.body[z]))]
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

/// The points on the way from `a` to `b`, a cell apart at most. The last is
/// `b` itself: with the steps added up it would be a little before or beyond
/// it, and what then went on from `b` could be in the wall that was looked for.
fn way(a: Vec3, b: Vec3) -> impl Iterator<Item = (f32, Vec3)> {
    let n = (b - a).abs().max_element().ceil().max(1.0);
    (1..=n as i32).map(move |k| (k as f32 / n, a.lerp(b, k as f32 / n)))
}

fn walk(cells: &mut Cells, a: Vec3, b: Vec3) -> Meet {
    let mut p = a;
    for (_, q) in way(a, b) {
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
    let mut last = la.floor().as_ivec3();
    for (t, p) in std::iter::once((0.0, la)).chain(way(la, lb)) {
        let c = p.floor().as_ivec3();
        if (t == 0.0 || c != last) && c.cmpge(IVec3::ZERO).all() && c.cmplt(body.dims).all() && blocks_ray(body.get(c)) {
            return Some((last, c, t));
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
            down: 0.0,
            width: 0.0,
            depth: 0.0,
            queue: VecDeque::new(),
            path: vec![],
            vel: Vec3::ZERO,
            looked: Vec2::NEG_INFINITY,
            due: 0,
            cut: u16::MAX,
            made: None,
            view: None,
            shown: vec![],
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
        let mut vel = self.dir * self.speed - Vec3::Y * self.down;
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
        let Vec2 { x: speed, y: down } = self.looked;
        Some(Sheet { queue, path: was, vel, speed, down, width: self.width, depth: self.depth, looked: self.looked, ..Sheet::new(self.from, self.dir) })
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
                    let vel = self.dir * self.speed - Vec3::Y * (self.down + G * STEP * (k as f32 + t));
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
        let axis = self.axis();
        let out = |p: Vec3| ((p[axis] - self.from[axis].round()) * self.dir[axis]).max(0.0) as i32;
        let wet = |k: usize| self.queue[k] != 0;
        let n = self.queue.len().min(end);
        let (mut runs, mut k) = (vec![], 0);
        while let Some(from) = (k..n).find(|&k| wet(k)) {
            let to = (from..n).find(|&k| !wet(k)).unwrap_or(n);
            let (a, b) = (self.path[from], self.path[to]);
            // (the newest is still on the lip, as deep as it is there)
            let (start, top) = if from <= 1 { (0, i32::MAX) } else { (out(a), a.y.round() as i32) };
            runs.push(Run { out: (start, out(b)), rows: (b.y.round() as i32, top), lands: to == end || to == usize::from(self.cut) + 1 });
            k = to;
        }
        let (across, half) = (self.from[2 - axis], (0.5 * self.width).clamp(0.5, 0.5 * BRICK as f32));
        let lanes = ((across - half).round() as i32, (across + half).round() as i32);
        (!runs.is_empty()).then(|| View::Own { speed: self.looked, depth: (self.depth.round() as i32).max(2), lanes, runs })
    }

    /// The axis it pours along, as an index of [`Vec3`] (0 or 2).
    fn axis(&self) -> usize {
        if self.dir.x == 0.0 {
            2
        } else {
            0
        }
    }

    /// The cells it takes up, by brick, in order.
    pub(crate) fn cells(&self, v: &View) -> Vec<(IVec3, Falling)> {
        let mut all = vec![];
        let mut put = |b: IVec3, bits: Falling| {
            if bits != Falling::default() {
                all.push((b, bits));
            }
        };
        match v {
            View::Made => self.made.iter().flat_map(|(c, v)| v.bricks(*c)).for_each(|(b, v)| put(b, v.bits(b.y * BRICK))),
            &View::Own { speed, depth, lanes, ref runs } => {
                let axis = self.axis();
                let (face, side) = ((self.from[axis].round() as i32).div_euclid(BRICK), self.dir[axis] as i32);
                let sill = if speed.y > 0.0 { self.from.y } else { self.from.y - above(self.depth) }.round() as i32;
                let row = lanes.0.div_euclid(BRICK);
                let lanes = (lanes.0 - row * BRICK, lanes.1 - row * BRICK);
                for &Run { out, rows: (foot, top), lands } in runs {
                    let nappe = Nappe { speed: speed.x, down: speed.y, depth, sill, foot, heap: lands };
                    let top = nappe.body(out.0).1.min(top);
                    let white: Vec<_> = (foot..top).map(|y| nappe.white(y)).map(|(lo, hi)| (lo.max(out.0), hi)).collect();
                    let far = white.iter().map(|w| w.1 - 1).fold(out.1, i32::max);
                    // (at the end of its way straight down)
                    let body = |x: i32| match nappe.body(x) {
                        _ if x < out.0 || x > out.1 => (0, 0),
                        (_, hi) if x == out.1 => (foot, hi.min(top)),
                        (lo, hi) => (lo, hi.min(top)),
                    };
                    let white = |y: i32| usize::try_from(y - foot).ok().and_then(|k| white.get(k).copied()).unwrap_or_default();
                    for off in out.0.div_euclid(BRICK)..=far.div_euclid(BRICK) {
                        let col = if side > 0 { face + off } else { face - 1 - off };
                        for y in foot.div_euclid(BRICK)..=(top - 1).div_euclid(BRICK) {
                            let b = if axis == 0 { IVec3::new(col, y, row) } else { IVec3::new(row, y, col) };
                            put(b, Falling::fill(axis / 2, side, off * BRICK, y * BRICK, lanes, body, white));
                        }
                    }
                }
            }
        }
        all.sort_unstable_by_key(|b| b.0.to_array());
        all.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1.add(&b.1);
            }
            same
        });
        all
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
    /// (`speed`: along and down. Down, it is out of a hole under water, from
    /// the layer below the lip.)
    pub(crate) fn pour(&mut self, lip: Lip, units: i32, speed: Vec2, depth: f32, width: f32) -> bool {
        let (x, z, axis, sill, side) = lip;
        let half = 0.5 * BRICK as f32;
        let mid = Vec3::new((x * BRICK) as f32 + half, sill as f32, (z * BRICK) as f32 + half);
        let along = if axis == 0 { Vec3::X } else { Vec3::Z };
        let fresh = || Sheet::new(mid + along * (half + OUT * f32::from(side)), along * f32::from(side));
        let sheet = self.sheets.entry(lip).or_insert_with(fresh);
        if !sheet.path.is_empty() && (sheet.down > 0.0) != (speed.y > 0.0) {
            // (what went over the lip goes on so, and what came from under it)
            self.loose.push(std::mem::replace(sheet, fresh()));
        }
        // the pace of a lip changes slowly: a sheet has one path
        let new = sheet.path.is_empty();
        let ease = |was: f32, now: f32| if new { now } else { was + (now - was) * 0.1 };
        sheet.speed = ease(sheet.speed, speed.x.abs());
        sheet.down = ease(sheet.down, speed.y);
        sheet.depth = ease(sheet.depth, depth);
        sheet.width = width;
        sheet.from.y = sill as f32 + if speed.y > 0.0 { -OUT } else { above(sheet.depth) };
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
                self.stale.extend(s.shown.drain(..).map(|b| b.0));
                return false;
            }
            let other = |now: f32, was: f32| (now - was).abs() > 0.06 * was.max(0.3);
            if s.path.is_empty() || other(s.speed, s.looked.x) || other(s.down, s.looked.y) || tick >= s.due {
                s.looked = Vec2::new(s.speed, s.down);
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
                self.stale.extend(s.shown.drain(..).map(|b| b.0));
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
                spread(&mut cells, net, at, d, landings);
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
                spread(&mut cells, net, to, d, landings);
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
        self.pour(lip, v.units, Vec2::new(v.speed, 0.0), v.depth as f32, BRICK as f32);
        let s = self.sheets.get_mut(&lip).unwrap();
        (s.looked, s.due, s.made) = (Vec2::new(s.speed, 0.0), tick + LOOK_AGAIN, Some((c, *v)));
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
            self.stale.extend(s.shown.drain(..).map(|b| b.0));
            s.units()
        })
    }

    /// The land in these bricks changed: look again where what falls there
    /// goes. (All of them together: a house that comes down is a hundred
    /// thousand, and every sheet was gone through for each.)
    pub(crate) fn unsettle(&mut self, changed: impl Iterator<Item = IVec3>) {
        if self.sheets.is_empty() && self.loose.is_empty() {
            return;
        }
        let changed: FastSet<IVec3> = changed.collect();
        for s in self.sheets.values_mut().chain(&mut self.loose) {
            let before = self.stale.len();
            self.stale.extend(s.shown.iter().map(|k| k.0).filter(|b| changed.contains(b)));
            if self.stale.len() > before {
                s.due = 0;
            }
        }
    }

    /// The bricks whose falling water looks different from what was last
    /// asked for, with the cells it takes up in them now. Like a column, a
    /// sheet shows its ripples at 20 Hz.
    pub(crate) fn changed(&mut self, tick: u64) -> Vec<(IVec3, Falling)> {
        use rayon::prelude::*;
        let mut dirty: FastMap<IVec3, Falling> = self.stale.drain(..).map(|b| (b, Falling::default())).collect();
        let mut sheets: Vec<_> = self.sheets.values_mut().chain(&mut self.loose).collect();
        let looks = |s: &mut &mut Sheet| {
            let now = s.now();
            if now == s.view || !ripples_now(column_of(s.from), tick) && s.view.as_ref().zip(now.as_ref()).is_some_and(|(was, now)| was.ripples(now)) {
                return vec![];
            }
            let is = now.as_ref().map_or(vec![], |v| s.cells(v));
            s.view = now;
            let was = std::mem::replace(&mut s.shown, is);
            let gone = |a: &[(IVec3, Falling)], b: &[(IVec3, Falling)]| {
                let same = |k: &(IVec3, Falling)| b.binary_search_by_key(&k.0.to_array(), |b| b.0.to_array()).is_ok_and(|i| b[i].1 == k.1);
                a.iter().filter(|k| !same(k)).map(|k| k.0).collect::<Vec<_>>()
            };
            [gone(&was, &s.shown), gone(&s.shown, &was)].concat()
        };
        let changed: Vec<Vec<IVec3>> = sheets.par_iter_mut().map(looks).collect();
        dirty.extend(changed.into_iter().flatten().map(|b| (b, Falling::default())));
        if dirty.is_empty() {
            return vec![];
        }
        for (b, bits) in self.sheets.values().chain(&self.loose).flat_map(|s| &s.shown) {
            if let Some(d) = dirty.get_mut(b) {
                d.add(bits);
            }
        }
        let mut dirty: Vec<_> = dirty.into_iter().collect();
        // (one column after another)
        dirty.sort_unstable_by_key(|b| (b.0.x, b.0.z, b.0.y));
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

/// A drop comes down at `at`: on all the columns it covers that it finds at
/// the same height, not in a heap on one.
fn spread(cells: &mut Cells, net: &Net, at: Vec3, d: &Drop, landings: &mut Vec<Landing>) {
    let half = 0.5 * cube(d.units);
    let (own, from, to) = (column_of(at), column_of(at - half), column_of(at + half));
    let edge = BRICK as f32;
    let mut rest = d.units;
    for c in (from.1..=to.1).flat_map(|z| (from.0..=to.0).map(move |x| (x, z))).filter(|&c| c != own) {
        let mid = Vec3::new((c.0 as f32 + 0.5) * edge, at.y, (c.1 as f32 + 0.5) * edge);
        let over = (0.5 * edge + half - (at - mid).abs()).min(Vec3::splat(edge.min(2.0 * half)));
        let cell = mid.floor().as_ivec3();
        let rests = under(net, c, mid) || !blocks_ray(cells.material(cell)) && blocks_ray(cells.material(cell - IVec3::Y));
        let units = (d.units as f32 * over.x * over.z / (4.0 * half * half)) as i32;
        if rests && units > 0 {
            landings.push(Landing { at: mid, vel: d.vel, units });
            rest -= units;
        }
    }
    landings.push(Landing { at, vel: d.vel, units: rest });
}

/// Edge of a cube of this much water, cells.
pub fn cube(units: i32) -> f32 {
    (units as f32 / PART as f32).cbrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What gets by a wall is not in it, far out as well, where numbers are
    /// half a thousandth of a cell apart: water that comes down inside of
    /// something has no place to be, and was lost.
    #[test]
    fn what_gets_by_a_wall_is_not_in_it() {
        use crate::rng::{hash2, unit};
        let mut world = World::with_chunks(IVec3::new(160, 2, 2));
        world.fill_box(IVec3::new(4800, 0, 0), IVec3::new(4848, 64, 64), crate::material::ids::STONE);
        let mut cells = Cells::new(&world);
        let (mut by, mut astray) = (0, 0);
        for i in 0..20_000 {
            let roll = |k: i32| unit(hash2(7, i, k));
            let a = Vec3::new(4848.5 + 8.0 * roll(0), 20.0 + 20.0 * roll(1), 20.0 + 20.0 * roll(2));
            let b = Vec3::new(4847.996 + 0.008 * roll(3), a.y - 6.0 * roll(4), a.z);
            let wall = |p: Vec3| p.x < 4848.0;
            match walk(&mut cells, a, b) {
                Meet::Nothing => assert!(!wall(b), "from {a} to {b}"),
                Meet::Land(at, _) => assert!(wall(b) && !wall(at), "from {a} to {b}: at {at}"),
            }
            by += i32::from(!wall(b));
            // (the steps added up do not get to the same place)
            let n = (b - a).abs().max_element().ceil().max(1.0);
            let sum = (0..n as i32).fold(a, |p, _| p + (b - a) / n);
            astray += i32::from(wall(sum) != wall(b));
        }
        assert!((5_000..15_000).contains(&by) && astray > 100, "{by} got by, {astray} would have been taken for others");
    }

    /// A house that comes down beside a dam changes a hundred thousand bricks
    /// at once: only the sheets that fall through one of them look again, and
    /// it does not take a second to know which.
    #[test]
    fn only_sheets_in_changed_land_look_again() {
        let mut air = Air::default();
        for i in 0..400 {
            let mut s = Sheet::new(Vec3::new(80.0, 800.0, 8.0 * i as f32 + 4.0), Vec3::X);
            s.due = 900;
            s.shown = (0..100).map(|y| (IVec3::new(10, y, i), Falling::default())).collect();
            air.loose.push(s);
        }
        let house = (0..120_000).map(|i| IVec3::new(100 + i % 50, i / 2500, i / 50 % 50));
        let t = std::time::Instant::now();
        air.unsettle(house.chain([IVec3::new(10, 40, 7), IVec3::new(10, 41, 7), IVec3::new(10, 99, 200)]));
        let took = t.elapsed();
        let due: Vec<_> = (0..400).filter(|&i| air.loose[i].due == 0).collect();
        assert_eq!(due, [7, 200]);
        assert_eq!(air.stale.len(), 3);
        assert!(took.as_millis() < 500, "{took:?}");
    }

    /// A fall is drawn where there is water on its way: not in the gap that
    /// a passing blade leaves in it, and as one whole without one.
    #[test]
    fn a_gap_in_a_fall_is_open() {
        let mut s = Sheet::new(Vec3::new(80.01, 404.0, 84.0), Vec3::X);
        (s.speed, s.looked, s.width, s.depth) = (1.5, Vec2::new(1.5, 0.0), 8.0, 8.0);
        let (mut p, mut vel) = (s.from, s.dir * s.speed);
        while p.y > 200.0 {
            s.path.push(p);
            p = fly(p, &mut vel);
        }
        let n = s.path.len();
        s.queue = vec![500_000; n - 1].into();
        // the layers in which some of it shows
        let rows = |s: &Sheet| {
            let mut on = std::collections::BTreeSet::new();
            for (b, bits) in s.cells(&s.now().unwrap()) {
                let any = (0..8).fold(0, |a, z| a | bits.body[z] | bits.white[z]);
                on.extend((0..BRICK).filter(|&y| any & layers(y, y + 1) != 0).map(|y| b.y * BRICK + y));
            }
            on
        };
        let foot = s.path[n - 1].y.round() as i32;
        assert!((foot..404).all(|y| rows(&s).contains(&y)));
        let (from, to) = (n / 2, n / 2 + 4);
        s.queue.range_mut(from..to).for_each(|v| *v = 0);
        let (top, low) = (s.path[from].y.round() as i32, s.path[to].y.round() as i32);
        assert!(top - low > 20);
        let on = rows(&s);
        for y in foot..404 {
            assert_eq!(on.contains(&y), !(low..top).contains(&y), "layer {y}, the gap is {low}..{top}");
        }
    }
}
