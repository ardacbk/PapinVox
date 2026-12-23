//! One step of the water: the shallow-water equations on the net.
//!
//! Every edge carries a speed. In a step it is pushed by the difference in
//! level between its two sides, dragged along by the water that comes into
//! the two columns it joins (their momentum is what moves, so a jump or a
//! bore runs at its true speed), held back by the bed and taken hold of by
//! bodies. All but the push is solved for the speed at the end of the step,
//! so none of it can overshoot. Then whole units of water move, never more
//! than a column has: the volume stays the same to the unit.
//!
//! Nothing may cross more than a column in a step: where deep water runs
//! fast, a tick is taken in two parts ([`parts`]).

use super::ground::{Ground, SKY};
use super::net::{Edge, Net, Node, State};
use super::PART;
use crate::physics::GRAVITY_MS2 as G;
use crate::sim::DT;
use crate::world::BRICK;
use crate::VOXEL_M;

/// Length of an edge, m.
pub(crate) const DX: f32 = VOXEL_M * BRICK as f32;
const STEP: f32 = DT as f32;
/// Manning's roughness of the ground.
const ROUGH: f32 = 0.028;
/// What brings the last slow swaying of a pool to rest, 1/s: water that
/// creeps is held back in proportion to its speed. Gone at 0.3 m/s.
const EBB: f32 = 0.6;
/// How well a stream's eddies mix it sideways, as a share of its depth times
/// its speed (0.6 of the depth times the shear speed over ground this rough).
const MIXES: f32 = 0.05;
/// Water this thin (cells) clings to the ground.
pub(crate) const FILM: f32 = 0.2;
/// Fastest water in the net, m/s: it stays under a column a step.
pub(crate) const FASTEST: f32 = 5.0;
/// The depth from which on waves run slower than they would, m: so that
/// they too stay under a column a step.
const DEEP_M: f32 = 1.3;
/// The most of a column that waves and current together may cross in a step.
const REACH: f32 = 0.8;
/// Water that has to drop further than this (cells) behind a sill falls.
pub(crate) const LIP: f32 = 8.0;
/// Speeds as whole numbers, for sums that do not depend on their order.
const FINE: f32 = 4096.0;

/// Units a tick through an opening `width` lanes wide, `depth` cells deep.
#[inline]
pub(crate) fn carried(u: f32, depth: f32, width: f32) -> f32 {
    u * (STEP / VOXEL_M) * depth * width * PART as f32
}

/// Units that change places in a step between two columns side by side that
/// are `deep` cells deep and run at `ua` and `ub` m/s past each other: the
/// current drags the slack water beside it along.
fn mixed(deep: f32, ua: f32, ub: f32, step: f32) -> i32 {
    let share = MIXES * deep * VOXEL_M * ua.abs().max(ub.abs()) * step / (DX * DX);
    (deep * (BRICK * BRICK * PART) as f32 * share.min(0.2)) as i32
}

/// What the edges of a node bring and take, summed as whole numbers.
#[derive(Clone, Copy, Default)]
pub(crate) struct Flux {
    /// Along each axis on the low and high side: flow (positive: up the
    /// axis), its amount, and amount times speed.
    q: [[i64; 2]; 2],
    size: [[i64; 2]; 2],
    m: [[i64; 2]; 2],
    /// Water that comes in from across each axis (or from above), and its
    /// amount times its speed along the axis.
    pub side_q: [i64; 2],
    pub side_m: [i64; 2],
    /// Units of it that came down from above, what the land was made with
    /// coming down here, and that times its speed along each axis.
    fell: i64,
    falls: i64,
    falls_m: [i64; 2],
    /// Units leaving in this step.
    out: i64,
    /// Its edges at the rim.
    rims: u8,
    /// What the edges carry and what they were made with, multiplied and
    /// summed, and the same for all of what they were made with.
    like: [i64; 2],
}

#[inline]
pub(crate) fn fine(u: f32) -> i64 {
    (u * FINE) as i64
}

#[inline]
fn mean(m: i64, q: i64) -> f32 {
    if q == 0 {
        0.0
    } else {
        m as f32 / (q as f32 * FINE)
    }
}

impl Flux {
    /// Speed of the water that passes the node, along an axis.
    fn speed(&self, axis: usize) -> f32 {
        mean(self.m[axis][0] + self.m[axis][1], self.size[axis][0] + self.size[axis][1])
    }

    /// What an edge of node `n` carries, `q` units at speed `u`. (What falls
    /// from a lip passes the node behind it by.)
    fn pass(&mut self, e: &Edge, n: u32, q: i32, u: f32) {
        let side = usize::from(e.a == n);
        if e.falls && (q > 0) != (side == 1) {
            return;
        }
        let size = i64::from(q.abs());
        self.q[e.axis][side] += i64::from(q);
        self.size[e.axis][side] += size;
        self.m[e.axis][side] += size * fine(u);
    }

    /// Compare what edge `e` of node `n` carries with what it was made with.
    fn compare(&mut self, e: &Edge, n: u32) {
        if e.q0 != 0 && !(e.falls && (e.q0 > 0) == (e.b == n)) {
            let q0 = i64::from(e.q0);
            self.like[0] += i64::from(e.q) * q0;
            self.like[1] += q0 * q0;
        }
    }

    /// How far the current a river was made with goes on here, 0..1. What
    /// holds it up are the bends and steps of its bed that it runs through:
    /// there is none of that for water that is dammed up or runs back. Up to
    /// a third less than it was is still that current.
    fn goes_on(&self) -> f32 {
        if self.like[1] == 0 {
            return 1.0;
        }
        let t = ((self.like[0] as f32 / self.like[1] as f32 - 0.3) / 0.4).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Water that comes in from across `axis`, with speed `u` along it.
    fn turn(&mut self, axis: usize, units: i32, u: f32) {
        self.side_q[axis] += i64::from(units);
        self.side_m[axis] += i64::from(units) * fine(u);
    }

    /// Water landing on the node from above with this speed.
    pub(crate) fn rain(&mut self, units: i32, vel: [f32; 2]) {
        self.fell += i64::from(units);
        for (k, u) in vel.into_iter().enumerate() {
            self.turn(k, units, u);
        }
    }

    /// The natural falls that come down on `node`, in a step of `parts`.
    fn under(&mut self, node: &Node, parts: i32) {
        for (_, v) in &node.feeds {
            let units = i64::from(v.units / parts);
            self.falls += units;
            for (m, u) in self.falls_m.iter_mut().zip(v.lands()) {
                *m += units * fine(u);
            }
        }
    }

    /// What the pool under a natural fall takes up of the push of the water
    /// that comes down on it, along `axis`: with that it runs on at `u`, as
    /// it was made to. Less where less comes down.
    fn soaked(&self, axis: usize, u: f32) -> f32 {
        if self.falls == 0 {
            return 0.0;
        }
        let share = (self.fell as f32 / self.falls as f32).min(1.0);
        share * (self.falls_m[axis] as f32 / FINE - self.falls as f32 * u)
    }

    /// What runs through node `n` in the land as made, as [`Flow::begin`]
    /// would sum it up.
    fn made(net: &Net, n: u32) -> Self {
        let passing = |n: u32| {
            let mut f = Self::default();
            for &e in &net.nodes[n as usize].links {
                let e = &net.edges[e as usize];
                f.pass(e, n, e.q0, e.u0);
            }
            f
        };
        let mut f = passing(n);
        let node = &net.nodes[n as usize];
        for &e in &node.links {
            let e = &net.edges[e as usize];
            let from = e.other(n);
            let far = &net.nodes[from as usize];
            if e.falls || endless(far) {
                continue;
            }
            let along = 1 - e.axis;
            let (own, u) = (f.speed(along), passing(from).speed(along));
            if (e.q0 > 0) == (e.b == n) {
                f.turn(along, e.q0.abs(), u);
            }
            let deep = (node.base - node.span.floor).min(far.base - far.span.floor).max(0.0);
            f.turn(along, mixed(deep, own, u, STEP), u);
        }
        for (_, v) in &node.feeds {
            f.rain(v.units, v.lands());
        }
        f.under(node, 1);
        f
    }
}

/// What the water already on its way does to the water in an edge.
struct Drift {
    /// Water that comes in, and that times its speed, as shares of what is
    /// in the edge.
    inflow: f32,
    brings: f32,
    /// The fastest of it, and how fast it comes up to a lip, m/s.
    fastest: f32,
    toward: f32,
}

impl Drift {
    /// Along axis `k`, through the middles of the two columns: `fa` and `fb`
    /// are what goes through them (None: there is a fall in between), `own`
    /// what is in the edge, `u0` the speed it was made with.
    fn new(fa: Option<&Flux>, fb: Option<&Flux>, k: usize, own: f32, u0: f32) -> Self {
        let mut d = Self { inflow: 0.0, brings: 0.0, fastest: 0.0, toward: 0.0 };
        let mut add = |q: f32, v: f32| {
            d.fastest = d.fastest.max(v.abs());
            d.inflow += q / own;
            d.brings += q * v / own;
        };
        for (f, up) in [(fa, 1.0), (fb, -1.0)] {
            let Some(f) = f else { continue };
            let side = usize::from(up < 0.0);
            let q = 0.5 * up * (f.q[k][0] + f.q[k][1]) as f32;
            if q > 0.0 {
                add(q, mean(f.m[k][side], f.size[k][side]));
            }
            add(0.5 * f.side_q[k] as f32, mean(f.side_m[k], f.side_q[k]));
        }
        d.brings -= [fa, fb].into_iter().flatten().map(|f| 0.5 * f.soaked(k, u0) / own).sum::<f32>();
        for (f, up, side) in [(fa, 1.0, 0), (fb, -1.0, 1)] {
            d.toward = f.map_or(d.toward, |f| d.toward.max(up * mean(f.m[k][side], f.size[k][side])));
        }
        d
    }
}

/// Speed the ground takes from water in a step, as a share of it.
fn bed(u: f32, radius: f32, step: f32) -> f32 {
    (G * ROUGH * ROUGH * u.abs() / (radius * radius.cbrt()) + EBB / (1.0 + 100.0 * u * u)) * step
}

/// The fastest water runs from `up` cells over a sill to `down` over it (no
/// more energy than it came with and falls by), where it is `depth` deep.
fn limit(up: f32, down: f32, depth: f32, d: &Drift, e: &Edge, falls: bool, held: f32) -> f32 {
    let came = if falls { d.toward } else { d.fastest };
    let most = (came * came + 2.0 * G * (up - down).max(0.0) * VOXEL_M).sqrt();
    if down >= 0.667 * up {
        return most;
    }
    // over a weir: at most the flow of its head
    let h = up * VOXEL_M + came * came / (2.0 * G);
    let over = 1.705 * (h * h.sqrt() - held).max(0.0) / VOXEL_M;
    // down a hole: at most what its head presses through it, a jet that
    // draws in to 0.6 of it (NaN: the lesser of the two is the first)
    let through = if falls { 0.6 * (2.0 * G * h).sqrt() * e.hole } else { f32::NAN };
    most.min(over.min(through) / depth)
}

/// Find the holes that deep water falls down, what holds the current of a
/// river up where it is not known, and how its ledges let it over: such that water that is as it was made goes
/// on that way, whatever is worked out and whatever is taken as it was.
pub(crate) fn steady(net: &mut Net, ground: &mut Ground) {
    for i in 0..net.live.len() {
        let e = &mut net.edges[net.live[i] as usize];
        if e.falls && e.hole.is_nan() {
            let (a, b) = (&net.nodes[e.a as usize], &net.nodes[e.b as usize]);
            let (up, low) = if a.level > b.level { (a, b) } else { (b, a) };
            // (shallower water than this gets down any)
            if up.level > e.gap.sill as f32 + 3.0 {
                e.hole = ground.hole(low.col, e.gap.sill - 1);
            }
        }
        let e = &net.edges[net.live[i] as usize];
        if e.push.is_nan() {
            let (push, weir, held) = support(net, e);
            let e = &mut net.edges[net.live[i] as usize];
            (e.push, e.weir, e.held) = (push, weir, held);
        }
    }
}

fn support(net: &Net, e: &Edge) -> (f32, f32, f32) {
    let (a, b) = (&net.nodes[e.a as usize], &net.nodes[e.b as usize]);
    let over = |n: &Node| (if n.natural() { n.base } else { n.span.lo as f32 } - e.gap.sill as f32).max(0.0);
    let (ha, hb) = (over(a), over(b));
    let (up, down) = (ha.max(hb), ha.min(hb));
    if up <= FILM {
        return (0.0, 1.0, 0.0);
    }
    let falls = down == 0.0 && e.falls;
    let depth = up.min(e.open());
    if falls && e.q0 == 0 {
        // the current goes by a corner of the ledge (as long as it stands no
        // higher there)
        let h = (up + super::QUIET) * VOXEL_M;
        return (0.0, 1.0, h * h.sqrt());
    }
    let (fa, fb) = (Flux::made(net, e.a), Flux::made(net, e.b));
    let d = Drift::new((!falls || ha > 0.0).then_some(&fa), (!falls || hb > 0.0).then_some(&fb), e.axis, e.own(ha, hb), e.u0);
    let most = limit(up, down, depth, &d, e, falls, 0.0);
    if falls {
        return (0.0, e.u0.abs() / most.max(0.01), 0.0);
    }
    let (g, _) = waves(a, b, up);
    let pull = g * (ha - hb) * VOXEL_M / DX * STEP;
    let push = e.u0 * (d.inflow + bed(e.u0, e.radius(ha, hb), STEP)) - d.brings - pull;
    (push, (e.u0.abs() / most.max(0.01)).max(1.0), 0.0)
}

impl Edge {
    fn open(&self) -> f32 {
        if self.gap.top >= SKY {
            f32::INFINITY
        } else {
            (self.gap.top - self.gap.sill) as f32
        }
    }

    /// Depth of the water in it, that stands `ha` and `hb` cells over its
    /// sill beside it.
    fn mean_depth(&self, ha: f32, hb: f32) -> f32 {
        (0.5 * (ha + hb)).clamp(0.5, self.open().max(0.5))
    }

    /// Units in it, and the radius the ground holds it back by, m.
    fn own(&self, ha: f32, hb: f32) -> f32 {
        self.mean_depth(ha, hb) * self.gap.width * (BRICK * PART) as f32
    }

    fn radius(&self, ha: f32, hb: f32) -> f32 {
        (self.mean_depth(ha, hb) * VOXEL_M).max(0.004)
    }
}

/// How a lip pours: from an edge into the air behind it.
pub(crate) struct Pour {
    pub edge: u32,
    pub units: i32,
    pub speed: f32,
    pub depth: f32,
}

/// The parts of a step that reach beyond the net.
#[derive(Default)]
pub(crate) struct Flow {
    pub flux: Vec<Flux>,
    pub pours: Vec<Pour>,
    /// Net units natural water gave in the step.
    pub nature: i64,
    pub moved: i64,
}

/// A river where nothing stirs it: it goes on as it is.
fn endless(n: &Node) -> bool {
    n.state == State::Rim && n.runs
}

/// Gravity in the water between two columns, held down where its waves
/// would run too fast, and the speed of the waves, m/s.
fn waves(a: &Node, b: &Node, depth: f32) -> (f32, f32) {
    // (they run faster where a body leaves little of the surface open)
    let deep = depth * VOXEL_M / (1.0 - a.stay.shut.max(b.stay.shut));
    let g = G * (DEEP_M / deep).min(1.0);
    (g, (g * deep).sqrt())
}

/// How many steps the next tick takes.
pub(crate) fn parts(net: &Net) -> i32 {
    let far = |e: &Edge| {
        let (a, b) = (&net.nodes[e.a as usize], &net.nodes[e.b as usize]);
        let depth = a.level.max(b.level) - e.gap.sill as f32;
        if depth <= FILM {
            return 0.0;
        }
        e.u.abs() + waves(a, b, depth).1
    };
    let far = net.live.iter().map(|&e| far(&net.edges[e as usize])).fold(0.0, f32::max);
    (far * STEP / (DX * REACH)).ceil().clamp(1.0, 2.0) as i32
}

impl Flow {
    /// Sum up what the edges carried in the last step, and what lands now
    /// (added with [`Flux::rain`] after [`Flow::begin`]). The tick is taken
    /// in `parts` steps.
    pub(crate) fn begin(&mut self, net: &Net, parts: i32) {
        self.flux.resize(net.nodes.len(), Flux::default());
        for &e in &net.live {
            let e = &net.edges[e as usize];
            self.flux[e.a as usize] = Flux::default();
            self.flux[e.b as usize] = Flux::default();
        }
        for &n in &net.awake {
            self.flux[n as usize] = Flux::default();
            self.flux[n as usize].under(&net.nodes[n as usize], parts);
        }
        for &e in &net.live {
            let e = &net.edges[e as usize];
            for n in [e.a, e.b] {
                let f = &mut self.flux[n as usize];
                f.compare(e, n);
                f.pass(e, n, e.q / parts, e.u);
                f.rims += u8::from(!e.falls && endless(&net.nodes[e.other(n) as usize]));
            }
        }
        // what turns the corner, and what mixes across
        for &e in &net.live {
            let e = &net.edges[e as usize];
            if e.falls {
                continue;
            }
            let (a, b) = (&net.nodes[e.a as usize], &net.nodes[e.b as usize]);
            let along = 1 - e.axis;
            let (ua, ub) = (self.flux[e.a as usize].speed(along), self.flux[e.b as usize].speed(along));
            let deep = (a.level - a.span.floor).min(b.level - b.span.floor).max(0.0);
            let mix = mixed(deep, ua, ub, STEP / parts as f32);
            let q = e.q / parts;
            for (far, n, u, q) in [(a, e.b, ua, q), (b, e.a, ub, -q)] {
                if !endless(far) {
                    self.flux[n as usize].turn(along, q.max(0) + mix, u);
                }
            }
        }
    }

    /// New speeds, then the water they carry: step `part` of `parts`.
    pub(crate) fn run(&mut self, net: &mut Net, part: i32, parts: i32) {
        self.pours.clear();
        self.nature = 0;
        if part == 0 {
            self.moved = 0;
        }
        for &e in &net.live {
            let (u, q, felt, falls) = self.edge(net, e, parts as f32);
            let edge = &mut net.edges[e as usize];
            edge.falls = falls;
            if part == 0 {
                (edge.was, edge.felt) = (edge.u, felt);
            } else if edge.felt.is_nan() {
                edge.felt = felt;
            } else if !felt.is_nan() {
                edge.felt += (felt - edge.felt) / (part + 1) as f32;
            }
            // (units of this step, until they have moved)
            (edge.u, edge.q) = (u, q / parts);
            let from = if q > 0 { edge.a } else { edge.b };
            self.flux[from as usize].out += i64::from(q.abs());
        }
        for i in 0..net.live.len() {
            let e = net.live[i];
            let edge = &mut net.edges[e as usize];
            if edge.q == 0 {
                continue;
            }
            let from = if edge.q > 0 { edge.a } else { edge.b };
            let vol = net.nodes[from as usize].vol;
            let out = self.flux[from as usize].out;
            if !endless(&net.nodes[from as usize]) && out > i64::from(vol) {
                // a column runs dry: each way out gets its share
                edge.q = (i64::from(edge.q) * i64::from(vol) / out) as i32;
            }
            let units = edge.q.abs();
            self.moved += i64::from(units);
        }
        for i in 0..net.live.len() {
            let e = net.live[i];
            let edge = &mut net.edges[e as usize];
            let units = edge.q.abs();
            if units == 0 {
                continue;
            }
            edge.q *= parts;
            let (from, to) = if edge.q > 0 { (edge.a, edge.b) } else { (edge.b, edge.a) };
            let (sill, speed, gap) = (edge.gap.sill as f32, edge.u, edge.gap);
            let falls = edge.falls;
            let giver = &mut net.nodes[from as usize];
            let depth = (giver.level.min(gap.top as f32) - sill).max(0.0);
            if endless(giver) {
                if falls {
                    // (it goes on by itself: `Water::feed`)
                    continue;
                }
                self.nature += i64::from(units);
            } else {
                giver.vol -= units;
            }
            let taker = &mut net.nodes[to as usize];
            if falls {
                self.pours.push(Pour { edge: e, units, speed, depth });
            } else if endless(taker) {
                self.nature -= i64::from(units);
            } else {
                taker.vol += units;
            }
        }
    }

    /// The speed at the end of the step, the units it carries in a tick, the
    /// speed as bodies felt it, and whether it falls from there.
    fn edge(&self, net: &Net, e: u32, parts: f32) -> (f32, i32, f32, bool) {
        let step = STEP / parts;
        let edge = &net.edges[e as usize];
        let (a, b) = (&net.nodes[edge.a as usize], &net.nodes[edge.b as usize]);
        let sill = edge.gap.sill as f32;
        let (ha, hb) = ((a.level - sill).max(0.0), (b.level - sill).max(0.0));
        let falls = a.level.min(b.level) < sill - LIP;
        if ha.max(hb) <= FILM || a.vol == 0 && b.vol == 0 {
            return (0.0, 0, f32::NAN, falls);
        }
        // Where the water is as it was made, it keeps its current: only the
        // difference is worked out at the rim. (Nothing goes up a fall.)
        let rim = if falls { endless(if ha > 0.0 { a } else { b }) } else { endless(a) || endless(b) };
        if rim && falls {
            return (edge.u0, edge.q0, f32::NAN, true);
        }
        let open = edge.open();
        let (g, fast) = waves(a, b, ha.max(hb));
        let pull = g * (ha - hb) * VOXEL_M / DX * step;
        let grip = edge.grip / parts;
        let bed = bed(edge.u, edge.radius(ha, hb), step);
        let goes_on = |n: &Node, k: u32| if endless(n) { 1.0 } else { self.flux[k as usize].goes_on() };
        let push = if edge.push == 0.0 { 0.0 } else { edge.push / parts * goes_on(a, edge.a).min(goes_on(b, edge.b)) };
        let mut d;
        let mut u;
        if rim {
            // Behind the rim the river goes on for good: a wave that comes
            // to it runs on into it and none comes back. That sets the speed
            // by how far the level is off.
            let both = a.natural() && b.natural();
            let head = if both { (a.level - a.base) - (b.level - b.base) } else { ha - hb };
            // (each of several such ways out of a column sees what the
            // others let out)
            let rims = self.flux[if endless(a) { edge.b } else { edge.a } as usize].rims.max(1) - 1;
            let ways = 1.0 + f32::from(rims) * fast * step / DX;
            u = (edge.u0 + head * VOXEL_M * g / (fast.max(0.01) * ways) + grip * edge.haul) / (1.0 + grip);
            d = Drift::new(None, None, edge.axis, 1.0, 0.0);
            d.fastest = edge.u0.abs();
        } else {
            let (fa, fb) = (&self.flux[edge.a as usize], &self.flux[edge.b as usize]);
            d = Drift::new((!falls || ha > 0.0).then_some(fa), (!falls || hb > 0.0).then_some(fb), edge.axis, edge.own(ha, hb), edge.u0);
            u = (edge.u + d.brings + pull + push + grip * edge.haul) / (1.0 + d.inflow + bed + grip);
        }
        d.fastest = d.fastest.max(edge.u.abs());
        let felt = u;
        let (up, down) = if u > 0.0 { (ha, hb) } else { (hb, ha) };
        let depth = up.min(open);
        if up <= FILM || (if u > 0.0 { a } else { b }).vol == 0 {
            return (0.0, 0, f32::NAN, falls);
        }
        let mut most = edge.weir * limit(up, down, depth, &d, edge, falls, edge.held) + push.abs();
        if edge.grip > 0.0 {
            // (a body may drive it faster)
            most = most.max(edge.haul.abs());
        }
        if most.is_finite() {
            u = u.clamp(-most, most);
        }
        u = u.clamp(-FASTEST, FASTEST);
        (u, carried(u, depth, edge.gap.width) as i32, felt, falls)
    }
}
