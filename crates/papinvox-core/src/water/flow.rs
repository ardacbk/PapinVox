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
//! Nothing may cross more than a column in a step. Where deep water runs
//! fast that takes two steps a tick, there and right beside it and nowhere
//! else ([`Quick`]): it is a few in a hundred of a river's columns, and most
//! of a flood's.
//!
//! A river is tens of thousands of columns, so the step goes over the net's
//! own records on all cores ([`super::slab`]), one kind of thing after the
//! other. Each writes only its own place, from what the ones before it left:
//! a column gathers what its edges bring. The sums are of whole numbers, so
//! nothing depends on who worked on what.

use super::drain::DROWNS;
use super::fall::Air;
use super::ground::{Column, Gap, Ground, Hole, SKY};
use super::net::{Course, Edge, Link, More, Net, Node, State, Stay, NONE};
use super::sheet::{Beside, Lot, Opening};
use super::slab::{blocks, find, pass, Marks, Over};
use super::{PART, QUIET, QUIET_MS, REST, STEADY, STEADY_FOR, STEADY_MS, STIR, STIR_MS};
use crate::crew::survey;
use crate::fasthash::FastMap;
use crate::physics::GRAVITY_MS2 as G;
use crate::sim::DT;
use crate::world::{World, BRICK};
use crate::VOXEL_M;

/// Length of an edge, m.
pub(crate) const DX: f32 = VOXEL_M * BRICK as f32;
pub(crate) const STEP: f32 = DT as f32;
/// Manning's roughness of the ground.
const ROUGH: f32 = 0.028;
/// What brings the last slow swaying of a pool to rest, 1/s: water that
/// creeps is held back in proportion to its speed. Gone at 0.3 m/s.
const EBB: f32 = 0.6;
/// How soon a river falls back into its current where something disturbed
/// it, 1/s: its eddies wear a wave or a wake down within some metres.
const EVENS: f32 = 0.5;
/// A river that stands this much higher or lower than it was made, cells,
/// is no longer led by its bed, and up to half of that it is in full.
const FLOOD: f32 = 16.0;
/// How well a stream's eddies mix it sideways, as a share of its depth times
/// its speed (0.6 of the depth times the shear speed over ground this rough).
const MIXES: f32 = 0.05;
/// Water this thin (cells) clings to the ground.
pub(crate) const FILM: f32 = 0.2;
/// Fastest water in the net, m/s: it stays under a column a step.
pub(crate) const FASTEST: f32 = 5.0;
/// The depth from which on waves run slower than they would, m: so that
/// they too stay under a column a step.
pub(crate) const DEEP_M: f32 = 1.3;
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

/// Units that change places in a tick between two columns side by side that
/// are `deep` cells deep and run at `ua` and `ub` m/s past each other: the
/// current drags the slack water beside it along.
#[inline]
fn mixed(deep: f32, ua: f32, ub: f32) -> f32 {
    let share = MIXES * deep * VOXEL_M * ua.abs().max(ub.abs()) * STEP / (DX * DX);
    deep * (BRICK * BRICK * PART) as f32 * share.min(0.2)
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

/// 0..1, and on both ends of that level.
#[inline]
fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What the edges of a node bring and take in a tick, summed as whole
/// numbers.
#[derive(Clone, Copy, Default)]
struct Flux {
    /// Along each axis on the low and high side: flow (positive: up the
    /// axis), its amount, and amount times speed.
    q: [[i64; 2]; 2],
    size: [[i64; 2]; 2],
    m: [[i64; 2]; 2],
    /// Its amount times the speed the river was made with there, if one was.
    m0: [[i64; 2]; 2],
    made: bool,
    from_above: Shower,
    /// Water that comes in from across each axis: units, that times its
    /// speed along the axis, and times the one it was made with.
    side_q: [i64; 2],
    side_m: [i64; 2],
    side_m0: [i64; 2],
    /// Its edges at the rim.
    rims: u8,
    /// What the edges carry and what they were made with, multiplied and
    /// summed, and the same for all of what they were made with.
    like: [i64; 2],
}

/// What comes into a node from above.
#[derive(Clone, Copy, Default)]
struct Shower {
    /// Units that came down, and that times their speed along each axis.
    fell: i64,
    fell_m: [i64; 2],
    /// The same of what the land was made with coming down here.
    falls: i64,
    falls_m: [i64; 2],
}

impl Shower {
    /// Water landing on the node from above with this speed.
    fn rain(&mut self, units: i32, vel: [f32; 2]) {
        self.fell += i64::from(units);
        for (m, u) in self.fell_m.iter_mut().zip(vel) {
            *m += i64::from(units) * fine(u);
        }
    }

    /// The natural falls that come down on `node`.
    fn under(&mut self, node: &Node) {
        for (_, v) in &node.feeds {
            let units = i64::from(v.units);
            self.falls += units;
            for (m, u) in self.falls_m.iter_mut().zip(v.lands()) {
                *m += units * fine(u);
            }
        }
    }
}

impl Flux {
    /// Water that comes in from across `axis`, with this speed along it.
    #[inline]
    fn turn(&mut self, axis: usize, units: i32, [u, u0]: [f32; 2]) {
        let units = i64::from(units);
        self.side_q[axis] += units;
        self.side_m[axis] += units * fine(u);
        if u0 != 0.0 {
            self.made = true;
            self.side_m0[axis] += units * fine(u0);
        }
    }

    /// What an edge along `axis` on one side of the node carries, `q` units
    /// at speed `u`. (What falls from a lip passes the node behind it by.)
    #[inline]
    fn pass(&mut self, axis: usize, side: usize, falls: bool, q: i32, [u, u0]: [f32; 2]) {
        if falls && (q > 0) != (side == 1) {
            return;
        }
        let size = i64::from(q.abs());
        self.q[axis][side] += i64::from(q);
        self.size[axis][side] += size;
        self.m[axis][side] += size * fine(u);
        if u0 != 0.0 {
            self.made = true;
            self.m0[axis][side] += size * fine(u0);
        }
    }

    /// How far the current a river was made with goes on here, 0..1: not
    /// where it is shut off or runs back. Up to a third less than it was is
    /// still that current.
    fn goes_on(&self) -> f32 {
        if self.like[1] == 0 {
            return 1.0;
        }
        ease((self.like[0] as f32 / self.like[1] as f32 - 0.3) / 0.4)
    }

    /// What runs through node `n` in the land as made.
    fn made(net: &Net, n: u32) -> Self {
        let mut f = Self::default();
        for (e, more) in net.ways_on(n) {
            f.pass(e.axis(), usize::from(e.a == n), e.falls, more.q0, [more.u0; 2]);
        }
        f
    }

    #[inline]
    fn pace(&self, m: &[[i64; 2]; 2]) -> [[f32; 2]; 2] {
        [0, 1].map(|k| [0, 1].map(|side| mean(m[k][side], self.size[k][side])))
    }

    #[inline]
    fn turned(&self, m: &[i64; 2]) -> [f32; 2] {
        [0, 1].map(|k| mean(m[k], self.side_q[k]))
    }

    /// What its edges find, and what a river or a fall adds to that.
    #[inline]
    fn stream(&self) -> (Stream, Option<Nature>) {
        let more = self.made || self.like[1] != 0 || self.rims != 0 || self.from_above.fell != 0 || self.from_above.falls != 0;
        let plain = Stream {
            flow: self.q.map(|q| q.map(|q| q as f32)),
            pace: self.pace(&self.m),
            turned: self.side_q.map(|q| q as f32),
            turned_u: self.turned(&self.side_m),
            more,
        };
        (plain, more.then(|| self.nature()))
    }

    fn nature(&self) -> Nature {
        let s = &self.from_above;
        Nature {
            pace0: self.pace(&self.m0),
            turned_u0: self.turned(&self.side_m0),
            goes_on: self.goes_on(),
            rain: s.fell as f32,
            rain_u: s.fell_m.map(|m| mean(m, s.fell)),
            falls: s.falls as f32,
            falls_m: s.falls_m.map(|m| m as f32 / FINE),
            fell: if s.falls == 0 { 0.0 } else { (s.fell as f32 / s.falls as f32).min(1.0) },
            rims: self.rims,
        }
    }
}

/// A node's [`Flux`] as its edges find it, by the tick.
#[derive(Clone, Copy, Default)]
struct Stream {
    /// Units that go through it along each axis on the low and the high side
    /// (positive: up the axis), and their speed there.
    flow: [[f32; 2]; 2],
    pace: [[f32; 2]; 2],
    /// Units that come in from across each axis, and their speeds along it.
    turned: [f32; 2],
    turned_u: [f32; 2],
    /// There is a [`Nature`] to it.
    more: bool,
}

impl Stream {
    /// What goes through its middle along axis `k`.
    #[inline]
    fn through(&self, k: usize) -> f32 {
        self.flow[k][0] + self.flow[k][1]
    }

    /// The same speeds as [`mean`] finds, of the two sides of an axis.
    #[inline]
    fn speed(&self, k: usize) -> f32 {
        let [low, high] = self.flow[k].map(f32::abs);
        let all = low + high;
        if all > 0.0 {
            (low * self.pace[k][0] + high * self.pace[k][1]) / all
        } else {
            0.0
        }
    }

    /// What comes in from across, and how fast: of both sides of the other
    /// axis.
    #[inline]
    fn turn(&mut self, along: usize, [low, high]: [[f32; 2]; 2]) {
        let units = low[0] + high[0];
        self.turned[along] = units;
        self.turned_u[along] = if units > 0.0 { (low[0] * low[1] + high[0] * high[1]) / units } else { 0.0 };
    }
}

/// What there is to a node besides where a river runs or water comes down.
/// (Most of a flood has none of it.)
#[derive(Clone, Copy, Default)]
struct Nature {
    /// The speeds of a [`Stream`] that the river was made with.
    pace0: [[f32; 2]; 2],
    turned_u0: [f32; 2],
    goes_on: f32,
    /// Units that come from above, and their speed along each axis.
    rain: f32,
    rain_u: [f32; 2],
    /// Units that natural falls bring down here, that times their speed, and
    /// the share of them that came.
    falls: f32,
    falls_m: [f32; 2],
    fell: f32,
    rims: u8,
}

/// A node's stream, and what there is to it besides.
type Past<'a> = (&'a Stream, Option<&'a Nature>);

impl Nature {
    /// What the pool under a natural fall takes up of the push of the water
    /// that comes down on it, along `axis`: with that it runs on at `u`, as
    /// it was made to. Less where less comes down.
    #[inline]
    fn soaked(&self, axis: usize, u: f32) -> f32 {
        if self.falls == 0.0 {
            return 0.0;
        }
        self.fell * (self.falls_m[axis] - self.falls * u)
    }
}

/// What the water already on its way does to the water in an edge.
struct Drift {
    /// Water that comes in, and that times its speed, as shares of what is
    /// in the edge.
    inflow: f32,
    brings: f32,
    /// What the bends and steps of a river's bed do to the speed of it on
    /// the way here, m/s a step: they lead it from the speed it was made
    /// with where it comes from to the one it was made with here.
    bends: f32,
    /// The fastest of it, and how fast it comes up to a lip, m/s.
    fastest: f32,
    toward: f32,
}

impl Drift {
    /// Along axis `k`, through the middles of the two columns: `a` and `b`
    /// are what goes through them (None: there is a fall in between), `own`
    /// what is in the edge, `u0` the speed it was made with. The step is one
    /// of `parts` of the tick.
    #[inline]
    fn new(a: Option<Past>, b: Option<Past>, k: usize, own: f32, u0: f32, parts: f32) -> Self {
        let mut d = Self { inflow: 0.0, brings: 0.0, bends: 0.0, fastest: 0.0, toward: 0.0 };
        let share = 0.5 / (own * parts);
        let mut add = |q: f32, v: f32, v0: f32| {
            d.fastest = d.fastest.max(v.abs());
            d.inflow += q * share;
            d.brings += q * v * share;
            d.bends += q * (u0 - v0) * share;
        };
        for (s, up, side) in [(a, 1.0, 0), (b, -1.0, 1)] {
            let Some((s, nature)) = s else { continue };
            let q = up * s.through(k);
            if q > 0.0 {
                add(q, s.pace[k][side], nature.map_or(0.0, |n| n.pace0[k][side]));
            }
            add(s.turned[k], s.turned_u[k], nature.map_or(0.0, |n| n.turned_u0[k]));
            // (the bed does not lead what comes from above)
            if let Some(n) = nature.filter(|n| n.rain > 0.0) {
                add(n.rain, n.rain_u[k], u0);
            }
        }
        let nature = [a, b].into_iter().flatten().filter_map(|s| s.1);
        d.brings -= nature.map(|n| n.soaked(k, u0) * share).sum::<f32>();
        for (s, up, side) in [(a, 1.0, 0), (b, -1.0, 1)] {
            d.toward = s.map_or(d.toward, |(s, _)| d.toward.max(up * s.pace[k][side]));
        }
        d
    }
}

impl Gap {
    #[inline]
    fn open(&self) -> f32 {
        if self.top >= SKY {
            f32::INFINITY
        } else {
            (self.top - self.sill) as f32
        }
    }

    /// Depth of the water in it, that stands `ha` and `hb` cells over its
    /// sill beside it.
    #[inline]
    fn mean_depth(&self, ha: f32, hb: f32) -> f32 {
        (0.5 * (ha + hb)).clamp(0.5, self.open().max(0.5))
    }

    /// Units in it, and the radius the ground holds it back by, m.
    #[inline]
    fn own(&self, ha: f32, hb: f32) -> f32 {
        self.mean_depth(ha, hb) * self.width * (BRICK * PART) as f32
    }

    #[inline]
    fn radius(&self, ha: f32, hb: f32) -> f32 {
        (self.mean_depth(ha, hb) * VOXEL_M).max(0.004)
    }
}

/// The cube root of a depth, to 1 part in 10 000: the same on every machine,
/// and much sooner found than the exact one.
#[inline]
fn cube_root(x: f32) -> f32 {
    // (a third of the exponent, then one step of Halley's)
    let y = f32::from_bits(x.to_bits() / 3 + 0x2a51_19f2);
    let cube = y * y * y;
    y * (cube + 2.0 * x) / (2.0 * cube + x)
}

/// Speed the ground takes from water in a step, as a share of it.
#[inline]
pub(crate) fn bed(u: f32, radius: f32, step: f32) -> f32 {
    (G * ROUGH * ROUGH * u.abs() / (radius * cube_root(radius)) + EBB / (1.0 + 100.0 * u * u)) * step
}

/// The fastest water runs from `up` cells over a sill to `down` over it (no
/// more energy than it came with and falls by), where it is `depth` deep.
/// (`hole`: [`Edge::hole`] of water that falls. If that stands deep it soon
/// closes over the hole, see [`super::drain`].)
#[inline]
fn limit(up: f32, down: f32, depth: f32, d: &Drift, hole: Option<f32>, held: f32) -> f32 {
    let came = if hole.is_some() { d.toward } else { d.fastest };
    let most = (came * came + 2.0 * G * (up - down).max(0.0) * VOXEL_M).sqrt();
    if down >= 0.667 * up {
        return most;
    }
    // over a weir: at most the flow of its head
    let h = up * VOXEL_M + came * came / (2.0 * G);
    let over = 1.705 * (h * h.sqrt() - held).max(0.0) / VOXEL_M;
    // down a hole: at most what its head presses through it, a jet that
    // draws in to 0.6 of it (NaN: the lesser of the two is the first)
    let through = hole.map_or(f32::NAN, |hole| 0.6 * (2.0 * G * h).sqrt() * hole);
    most.min(over.min(through) / depth)
}

/// Gravity in the water between two columns, held down where its waves
/// would run too fast, and the speed of the waves, m/s. `shut`: the share of
/// the room there that bodies take up.
#[inline]
fn waves(shut: f32, depth: f32) -> (f32, f32) {
    // (they run faster where a body leaves little of the surface open)
    let deep = depth * VOXEL_M / (1.0 - shut);
    let g = G * (DEEP_M / deep).min(1.0);
    (g, (g * deep).sqrt())
}

/// How a river's ledge lets it over ([`Edge::weir`], [`Edge::held`]): such
/// that water that is as it was made goes on that way.
fn support(net: &Net, e: u32) -> (f32, f32) {
    let (e, more) = (&net.edges[e as usize], net.more(e));
    let (a, b) = (&net.nodes[e.a as usize], &net.nodes[e.b as usize]);
    let over = |n: &Node| (if n.natural() { n.base } else { n.span.lo as f32 } - e.gap.sill as f32).max(0.0);
    let (ha, hb) = (over(a), over(b));
    let up = ha.max(hb);
    if up <= FILM || ha.min(hb) > 0.0 || !e.falls {
        return (1.0, 0.0);
    }
    if more.q0 == 0 {
        // the current goes by a corner of the ledge (as long as it stands no
        // higher there)
        let h = (up + QUIET) * VOXEL_M;
        return (1.0, h * h.sqrt());
    }
    let (sa, sb) = (Flux::made(net, e.a).stream(), Flux::made(net, e.b).stream());
    let d = Drift::new((ha > 0.0).then_some((&sa.0, sa.1.as_ref())), (hb > 0.0).then_some((&sb.0, sb.1.as_ref())), e.axis(), e.gap.own(ha, hb), more.u0, 1.0);
    (more.u0.abs() / limit(up, 0.0, up.min(e.gap.open()), &d, Some(more.hole), 0.0).max(0.01), 0.0)
}

/// What a body in an edge feels of the water there.
#[derive(Clone, Copy)]
pub(crate) struct Felt {
    /// The speed the forces on the water led to, m/s (NaN: there is none).
    pub speed: f32,
    /// What the head and the ground add to that in a tick, m/s: a body in the
    /// way has it stand against it, whether it moves or not.
    pub stands: f32,
    /// How much of its speed the water gives away in a tick, with what comes
    /// and goes in it: 1 is that of what is in the edge.
    pub turns: f32,
}

impl Felt {
    const NONE: Felt = Felt { speed: f32::NAN, stands: 0.0, turns: 1.0 };

    /// Of two steps it is the mean.
    fn and(self, next: Felt) -> Felt {
        match (self.speed.is_nan(), next.speed.is_nan()) {
            (_, true) => self,
            (true, _) => next,
            _ => Felt { speed: 0.5 * (self.speed + next.speed), stands: 0.5 * (self.stands + next.stands), turns: 0.5 * (self.turns + next.turns) },
        }
    }
}

/// What a step makes of the water in an edge.
struct Run {
    /// Its speed at the end of the step, and the units it carries in a tick.
    u: f32,
    q: i32,
    felt: Felt,
    /// The water falls from there.
    falls: bool,
}

impl Edge {
    /// Would waves and current cross more of a column than they may in a
    /// whole tick?
    #[inline]
    fn fast(&self, a: &Node, b: &Node) -> bool {
        let depth = a.level.max(b.level) - self.gap.sill as f32;
        depth > FILM && self.u.abs() + waves(a.shut.max(b.shut), depth).1 > REACH * DX / STEP
    }

    /// Is there no water in it, nor any that comes to it?
    #[inline]
    fn is_dry(&self, a: &Node, b: &Node) -> bool {
        a.vol == 0 && b.vol == 0 && a.level.min(b.level) >= self.gap.sill as f32 - LIP && !self.falls && !self.more
    }

    /// It with what is beside it, if there is nothing to it that only
    /// [`Edge::run`] knows of: a river that was made or its rim, water that
    /// falls or comes down, a body that has a hold on it.
    #[inline]
    fn plain(&self, a: &Node, b: &Node, [(sa, na), (sb, nb)]: [Past; 2], parts: i32, jolt: f32) -> Option<Opening> {
        let sill = self.gap.sill as f32;
        if na.is_some() || nb.is_some() || self.more {
            return None;
        }
        if a.level.min(b.level) < sill - LIP || a.level.max(b.level) - sill <= FILM || a.endless() || b.endless() || self.led(a, b) > 0.0 {
            return None;
        }
        let k = self.axis();
        let beside = |n: &Node, s: &Stream, up: f32, side: usize| Beside {
            head: (n.level - sill).max(0.0),
            wet: if n.vol > 0 { 1.0 } else { 0.0 },
            comes: up * s.through(k),
            pace: s.pace[k][side],
            turned: s.turned[k],
            turned_u: s.turned_u[k],
        };
        let free = 1.0 - a.shut.max(b.shut);
        let (a, b) = (beside(a, sa, 1.0, 0), beside(b, sb, -1.0, 1));
        Some(Opening { u: self.u, open: self.gap.open(), width: self.gap.width, free, parts: parts as f32, jolt, a, b })
    }

    /// How far the bed of a river leads the water that runs here, 0..1: as
    /// long as it stands about as high as it was made.
    #[inline]
    fn led(&self, a: &Node, b: &Node) -> f32 {
        if !a.natural() || !b.natural() {
            return 0.0;
        }
        ease(2.0 - 2.0 / FLOOD * (a.level - a.base).abs().max((b.level - b.base).abs()))
    }

    /// What the fall of a river's bed adds to its speed in a step, there
    /// where its level shows none of it: as much as the bed takes.
    #[inline]
    fn drive(&self, u0: f32, a: &Node, b: &Node, step: f32) -> f32 {
        let sill = self.gap.sill as f32;
        let (ha, hb) = ((a.base - sill).max(0.0), (b.base - sill).max(0.0));
        if ha.max(hb) <= FILM {
            return 0.0;
        }
        let (g, _) = waves(0.0, ha.max(hb));
        u0 * bed(u0, self.gap.radius(ha, hb), step) - g * (ha - hb) * VOXEL_M / DX * step
    }

    /// Step it between its ends, through which goes what `sa` and `sb` tell.
    /// `rests`: how it runs when nothing stirs it. `jolt`: see
    /// [`Opening::jolt`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run(&self, more: &More, a: &Node, b: &Node, [sa, sb]: [Past; 2], rests: &Course, parts: i32, jolt: f32) -> Run {
        let parts = parts as f32;
        let step = STEP / parts;
        let sill = self.gap.sill as f32;
        let (ha, hb) = ((a.level - sill).max(0.0), (b.level - sill).max(0.0));
        let falls = a.level.min(b.level) < sill - LIP;
        let dry = Run { u: 0.0, q: 0, felt: Felt::NONE, falls };
        if ha.max(hb) <= FILM || a.vol == 0 && b.vol == 0 {
            return dry;
        }
        // Where the water rests, it keeps its current: only the difference
        // is worked out at the rim. (Nothing goes up a fall.)
        let rim = if falls { if ha > 0.0 { a } else { b }.endless() } else { a.endless() || b.endless() };
        if rim && falls {
            return Run { u: more.u0, q: more.q0, ..dry };
        }
        let (g, fast) = waves(a.shut.max(b.shut), ha.max(hb));
        let pull = g * (ha - hb) * VOXEL_M / DX * step;
        let grip = more.grip / parts;
        let goes_on = |n: &Node, s: Past| s.1.filter(|_| !n.endless()).map_or(1.0, |s| s.goes_on);
        let leads = if falls { 0.0 } else { self.led(a, b) };
        let mut d;
        let mut u;
        let (stands, turns);
        if rim {
            // Behind the rim the river goes on for good: a wave that comes
            // to it runs on into it and none comes back. That sets the speed
            // by how far the level is off.
            let head = if rests.head.is_nan() { ha - hb } else { a.level - b.level - rests.head };
            // (each of several such ways out of a column sees what the
            // others let out)
            let rims = if a.endless() { sb } else { sa }.1.map_or(1, |s| s.rims.max(1)) - 1;
            let ways = 1.0 + f32::from(rims) * fast * step / DX;
            let head = head * VOXEL_M * g / (fast.max(0.01) * ways);
            u = (rests.u + head + grip * more.haul) / (1.0 + grip);
            (stands, turns) = (head, 1.0);
            d = Drift::new(None, None, 0, 1.0, 0.0, parts);
        } else {
            let own = self.gap.own(ha, hb);
            d = Drift::new((!falls || ha > 0.0).then_some(sa), (!falls || hb > 0.0).then_some(sb), self.axis(), own, more.u0, parts);
            let bed = bed(self.u, self.gap.radius(ha, hb), step);
            // (and what keeps a current up does so where there is one)
            let goes = if leads > 0.0 { leads * goes_on(a, sa).min(goes_on(b, sb)) } else { 0.0 };
            let evens = if a.runs || b.runs { goes * EVENS * step } else { 0.0 };
            let drive = if goes > 0.0 { goes * self.drive(more.u0, a, b, step) } else { 0.0 };
            d.bends *= leads;
            let holds = 1.0 + d.inflow + bed + evens;
            u = (self.u + d.brings + d.bends + pull + jolt + drive + evens * more.u0 + grip * more.haul) / (holds + grip);
            (stands, turns) = (pull + drive - bed * u, holds);
        }
        d.fastest = d.fastest.max(self.u.abs() + jolt.abs()).max(leads * more.u0.abs());
        let felt = Felt { speed: u, stands: stands * parts, turns: turns * parts };
        let (up, down) = if u > 0.0 { (ha, hb) } else { (hb, ha) };
        let depth = up.min(self.gap.open());
        if up <= FILM || (if u > 0.0 { a } else { b }).vol == 0 {
            return dry;
        }
        let mut most = more.weir * limit(up, down, depth, &d, falls.then_some(more.hole), more.held) + d.bends.abs();
        if more.grip > 0.0 {
            // (a body may drive it faster)
            most = most.max(more.haul.abs());
        }
        if most.is_finite() {
            u = u.clamp(-most, most);
        }
        u = u.clamp(-FASTEST, FASTEST);
        Run { u, q: carried(u, depth, self.gap.width) as i32, felt, falls }
    }
}

impl Node {
    /// It stands as it was made to.
    pub(crate) fn at_base(&self) -> bool {
        self.natural() && self.stay() == Stay::NONE && (self.level - self.base).abs() < QUIET
    }

    /// Does this water at rest feel the water `near` it, that runs `off` m/s
    /// faster or slower than it did and stands `up` cells higher or lower
    /// (NaN: as high as it did not)? `rough`: see [`Flow::rough`].
    fn feels(&self, near: &Node, off: f32, up: f32, rough: f32) -> bool {
        let (off, least) = (off / (1.0 + rough), STIR * (1.0 + rough));
        if self.endless() {
            let up = if up.is_nan() { near.level - self.level } else { up.abs() };
            near.vol > 0 && (off > STIR_MS || up > least)
        } else {
            self.vol > 0 && (off > STIR_MS || (self.level - self.lain).abs() > least)
        }
    }
}

/// What has to be stepped twice in this tick: the edges that are too fast
/// for one step, all others at their ends, and the nodes those join.
#[derive(Default)]
struct Quick {
    edges: Marks,
    nodes: Marks,
    /// The edges that are too fast, and the nodes at their ends.
    fast: Marks,
    ends: Marks,
}

/// What an edge brings one of its ends in the second half of a step: which
/// edge, which end, and units.
type Later = (u32, usize, i32);

impl Quick {
    /// Find out what is, by the edges that are too fast.
    fn round(&mut self, net: &Net) {
        let Self { edges: all, nodes: joined, fast, ends } = self;
        let (nodes, edges) = (&net.nodes, &net.edges);
        if fast.is_empty() {
            all.clear();
            joined.clear();
            return;
        }
        // (every end of an edge that is stepped is busy)
        ends.pick(&net.busy, nodes, |_, n, (): &mut ()| n.busy() && n.links.iter().any(|l| fast.has(l.edge())));
        all.pick(&net.live, edges, |_, e, (): &mut ()| e.live() && (ends.has(e.a as usize) || ends.has(e.b as usize)));
        joined.pick(&net.busy, nodes, |_, n, (): &mut ()| n.busy() && n.links.iter().any(|l| all.has(l.edge())));
    }

    /// In how many steps edge `e` takes the tick.
    #[inline]
    fn parts(&self, e: usize) -> i32 {
        1 + i32::from(!self.edges.is_empty() && self.edges.has(e))
    }

    /// What goes through an edge in a whole step comes to a node that takes
    /// two in both of them. (All of it in the first would heap the water up
    /// where a current runs in and draw it down where it runs out, and so
    /// drive it on, as hard as down a steep hill.)
    fn halve(&self, nodes: &[Node], gives: &mut [[i32; 2]]) -> Vec<Later> {
        let all = &*gives;
        let later = find(Over::Marked(&self.nodes), nodes, |_, n, later: &mut Vec<Later>| {
            let whole = n.links.iter().filter(|l| !self.edges.has(l.edge()));
            later.extend(whole.map(|l| (l.edge() as u32, l.end(), all[l.edge()][l.end()] / 2)));
        })
        .concat();
        later.iter().for_each(|&(e, end, half)| gives[e as usize][end] -= half);
        later
    }
}

/// How a lip pours: from an edge into the air behind it.
pub(crate) struct Pour {
    pub edge: u32,
    pub units: i32,
    pub speed: f32,
    pub depth: f32,
    /// And downwards: out of a hole under water, not over the lip (0).
    pub down: f32,
}

/// Water that comes down on a node, units, and its speed along x and z.
pub(crate) type Rain = (u32, i32, [f32; 2]);

/// What there is to work out before the step.
#[derive(Default)]
struct Due {
    /// Edges that water falls from, down a hole that is yet to be looked at,
    /// and the node with that.
    holes: Vec<(u32, u32)>,
    /// Ledges of a river that are yet to be looked at ([`support`]).
    ledges: Vec<u32>,
    /// Holes that water stands too deep beside to fall down them: a column of
    /// each and the layer over it.
    drowned: Vec<(Column, i32)>,
}

/// What the step works with besides the net: by node, for as long as it
/// takes.
#[derive(Default)]
pub(crate) struct Flow {
    /// Speeds of what passes a node along each axis, and the ones it was
    /// made with there.
    speeds: Vec<[[f32; 2]; 2]>,
    streams: Vec<Stream>,
    natures: Vec<Nature>,
    /// What a node gets in a step, less what it gives.
    sums: Vec<i32>,
    /// What comes down on some, and which of them that is.
    showers: Vec<Shower>,
    under: Vec<u32>,
    quick: Quick,
    /// What went over the lips in the last tick.
    pours: Vec<Pour>,
    /// See [`Due::drowned`].
    drowned: Vec<(Column, i32)>,
    /// The water in the edges that bodies have a hold on, as they feel it.
    felt: FastMap<u32, Felt>,
    /// What the ground that shakes adds to the speed of the water on it in a
    /// tick, m/s along x and z: that stays behind where the ground goes.
    pub jolt: [f32; 2],
    /// How many times harder water at rest is to wake than it is on ground
    /// that is still, less one.
    pub rough: f32,
    /// Net units natural water gave in it, and all that moved.
    pub nature: i64,
    pub moved: i64,
}

/// What a tick leaves to be seen to.
#[derive(Default)]
pub(crate) struct Stirred {
    /// Water at rest that feels the water beside it.
    pub wake: Vec<u32>,
    /// Water that has been still or steady for long enough, and how it rests.
    pub rest: Vec<(u32, State)>,
}

impl Flow {
    pub(crate) fn pours(&self) -> &[Pour] {
        &self.pours
    }

    /// The holes that water has to close over from now on.
    pub(crate) fn drowned(&mut self) -> Vec<(Column, i32)> {
        std::mem::take(&mut self.drowned)
    }

    /// What bodies felt of the water in edge `e` ([`Flow::felt`]).
    pub(crate) fn felt(&self, e: u32) -> Option<Felt> {
        self.felt.get(&e).copied().filter(|f| !f.speed.is_nan())
    }

    /// One tick of the water in `net`. `rain`: what comes down on nodes,
    /// `fed`: the ones that natural falls come down on.
    pub(crate) fn tick(&mut self, net: &mut Net, world: &World, air: &Air, rain: &[Rain], fed: &[u32]) -> Stirred {
        (self.nature, self.moved) = (0, 0);
        self.pours.clear();
        self.felt.clear();
        self.speeds.resize(net.nodes.len(), Default::default());
        self.streams.resize(net.nodes.len(), Stream::default());
        self.natures.resize(net.nodes.len(), Nature::default());
        self.sums.resize(net.nodes.len(), 0);
        self.under.resize(net.nodes.len(), NONE);
        self.prepare(net, world);
        self.shower(net, rain, fed);
        self.steps(net);
        let drains = std::mem::take(&mut net.drains);
        drains.iter().for_each(|d| d.run(net, air, &mut self.pours));
        net.drains = drains;
        for &(n, ..) in rain {
            self.under[n as usize] = NONE;
        }
        fed.iter().for_each(|&n| self.under[n as usize] = NONE);
        Self::stirred(net, self.rough)
    }

    /// All water goes one step, and in two what is too quick for that.
    fn steps(&mut self, net: &mut Net) {
        let mut quick = std::mem::take(&mut self.quick);
        quick.round(net);
        let later = self.step(net, &quick, None);
        if !quick.edges.is_empty() {
            self.step(net, &quick, Some(later));
        }
        self.quick = quick;
    }

    /// Find the holes that deep water falls down and how a river's ledges
    /// let it over, where that is not known, the holes it closes over, and
    /// the edges that are too fast.
    fn prepare(&mut self, net: &mut Net, world: &World) {
        let (nodes, mores) = (&net.nodes, &net.mores);
        let due = self.quick.fast.pick(&net.live, &net.edges, |i, e, due: &mut Due| {
            if !e.live() {
                return false;
            }
            let (a, b) = (&nodes[e.a as usize], &nodes[e.b as usize]);
            let more = if e.more { &mores[i] } else { &More::NONE };
            if more.weir.is_nan() {
                due.ledges.push(i as u32);
            }
            // (shallower water than this gets down any)
            let depth = a.level.max(b.level) - e.gap.sill as f32;
            if e.falls && depth > 3.0 {
                let behind = if a.level > b.level { e.b } else { e.a };
                if more.hole.is_nan() {
                    due.holes.push((i as u32, behind));
                } else if depth > DROWNS * more.hole {
                    due.drowned.push((nodes[behind as usize].col, e.gap.sill));
                }
            }
            e.fast(a, b)
        });
        let holes: Vec<_> = due.iter().flat_map(|d| &d.holes).map(|&(e, n)| (e, net.nodes[n as usize].col, net.edges[e as usize].gap.sill - 1)).collect();
        let found = survey(|| Ground::new(world), &holes, |ground, &(_, c, y)| ground.hole(c, y).map_or(f32::INFINITY, |hole: Hole| hole.room()));
        self.drowned = due.iter().flat_map(|d| &d.drowned).copied().collect();
        for ((e, c, y), hole) in holes.into_iter().zip(found) {
            net.change(e, |more| more.hole = hole);
            let e = &net.edges[e as usize];
            // (in the tick it is found already)
            if net.nodes[e.a as usize].level.max(net.nodes[e.b as usize].level) - e.gap.sill as f32 > DROWNS * hole {
                self.drowned.push((c, y + 1));
            }
        }
        self.drowned.sort_unstable();
        self.drowned.dedup();
        let ledges: Vec<u32> = due.iter().flat_map(|d| &d.ledges).copied().collect();
        let found = survey(|| (), &ledges, |(), &e| support(net, e));
        for (e, held) in ledges.into_iter().zip(found) {
            net.change(e, |more| (more.weir, more.held) = held);
        }
    }

    /// Sum up what comes down on the nodes.
    fn shower(&mut self, net: &Net, rain: &[Rain], fed: &[u32]) {
        self.showers.clear();
        let mut on = |n: u32| {
            let at = &mut self.under[n as usize];
            if *at == NONE {
                *at = self.showers.len() as u32;
                self.showers.push(Shower::default());
            }
            *at as usize
        };
        let fed: Vec<_> = fed.iter().map(|&n| (on(n), n)).collect();
        let rain: Vec<_> = rain.iter().map(|&(n, units, vel)| (on(n), units, vel)).collect();
        fed.into_iter().for_each(|(at, n)| self.showers[at].under(&net.nodes[n as usize]));
        rain.into_iter().for_each(|(at, units, vel)| self.showers[at].rain(units, vel));
    }

    /// Step all water, or for the second time what is `quick`, to which the
    /// other edges still bring `rest`. Returns that, the first time.
    fn step(&mut self, net: &mut Net, quick: &Quick, rest: Option<Vec<Later>>) -> Vec<Later> {
        let again = rest.is_some();
        self.gather(net, quick, again);
        let pouring = self.push(net, quick, again);
        for (e, end, units) in rest.into_iter().flatten() {
            net.gives[e as usize][end] = units;
        }
        self.moved += Self::share(net, quick, &mut self.sums, again);
        let later = if again { vec![] } else { quick.halve(&net.nodes, &mut net.gives) };
        for &(e, end, half) in &later {
            let edge = &net.edges[e as usize];
            self.sums[if end == 0 { edge.a } else { edge.b } as usize] -= half;
            self.moved -= i64::from(half.max(0));
        }
        for e in pouring {
            let edge = &net.edges[e as usize];
            let giver = &net.nodes[if edge.u > 0.0 { edge.a } else { edge.b } as usize];
            let depth = (giver.level.min(edge.gap.top as f32) - edge.gap.sill as f32).max(0.0);
            let units = edge.q.abs() / quick.parts(e as usize);
            if units > 0 {
                self.pours.push(Pour { edge: e, units, speed: edge.u, down: 0.0, depth });
            }
        }
        self.nature += Self::carry(net, quick, &self.sums, again);
        later
    }

    /// Sum up what goes through the nodes at the pace of the last step.
    ///
    /// Where nothing but water that runs over open land comes to a node, and no
    /// current of a river goes by, it has two terms to a sum at most, and those add up to the same whichever
    /// is first. Anywhere else the sums are of whole numbers ([`Flux`]).
    fn gather(&mut self, net: &Net, quick: &Quick, again: bool) {
        let Net { nodes, edges, mores, busy, .. } = net;
        let at = if again { Over::Marked(&quick.nodes) } else { Over::Busy(busy) };
        // (the edges of a river at rest carry on, stepped or not)
        fn live<'a>(n: &'a Node, edges: &'a [Edge]) -> impl Iterator<Item = (Link, &'a Edge)> {
            let runs = n.endless();
            n.links.iter().map(|&l| (l, &edges[l.edge()])).filter(move |(_, e)| runs || e.live())
        }
        let (showers, under) = (&self.showers, &self.under);
        // what passes, and how fast that is along each axis
        blocks(at, &mut self.speeds, &mut self.streams, |from, speeds, streams| {
            for (n, (speed, s)) in (from..).zip(speeds.iter_mut().zip(streams)) {
                let node = &nodes[n];
                if !at.takes(n) || !node.busy() {
                    continue;
                }
                let (mut taken, mut plain) = (0u8, under[n] == NONE && !node.endless());
                *s = Stream::default();
                for (l, e) in live(node, edges) {
                    let (axis, side) = (e.axis(), 1 - l.end());
                    let place = 1 << (2 * axis + side);
                    plain &= taken & place == 0 && !e.falls && !e.more;
                    taken |= place;
                    s.flow[axis][side] = e.q as f32;
                    s.pace[axis][side] = e.u;
                }
                if plain {
                    *speed = [[s.speed(0), 0.0], [s.speed(1), 0.0]];
                    continue;
                }
                s.more = true;
                let (mut size, mut m) = ([0; 2], [[0; 2]; 2]);
                for (l, e) in live(node, edges) {
                    if e.falls && (e.q > 0) != (l.end() == 0) {
                        continue;
                    }
                    let q = i64::from(e.q.abs());
                    size[e.axis()] += q;
                    m[e.axis()][0] += q * fine(e.u);
                    m[e.axis()][1] += q * fine(mores[l.edge()].u0);
                }
                *speed = [0, 1].map(|k| m[k].map(|m| mean(m, size[k])));
            }
        });
        // what turns the corner, and what mixes across
        let speeds = &self.speeds;
        let deep = |e: &Edge, a: &Node, b: &Node| (a.level.min(b.level) - e.gap.sill as f32).max(0.0);
        let far = |l: Link, e: &Edge| if l.end() == 0 { e.b } else { e.a } as usize;
        blocks(at, &mut self.streams, &mut self.natures, |from, streams, natures| {
            for (n, (s, nature)) in (from..).zip(streams.iter_mut().zip(natures)) {
                let node = &nodes[n];
                if !at.takes(n) || !node.busy() {
                    continue;
                }
                let mut plain = !s.more;
                if plain {
                    // (units and how fast, from both sides of each axis)
                    let mut across = [[[0.0; 2]; 2]; 2];
                    for (l, e) in live(node, edges) {
                        let (axis, side, other) = (e.axis(), 1 - l.end(), far(l, e));
                        let there = &nodes[other];
                        let [u, u0] = speeds[other][1 - axis];
                        // (the current of a river counts beside it, too)
                        plain &= !there.endless() && u0 == 0.0;
                        let comes = if side == 0 { s.flow[axis][0] } else { -s.flow[axis][1] }.max(0.0);
                        across[1 - axis][side] = [comes + mixed(deep(e, node, there), speeds[n][1 - axis][0], u), u];
                    }
                    if plain {
                        across.into_iter().enumerate().for_each(|(k, sides)| s.turn(k, sides));
                        continue;
                    }
                }
                let mut f = Flux { from_above: showers.get(under[n] as usize).copied().unwrap_or_default(), ..Default::default() };
                for (l, e) in live(node, edges) {
                    let (axis, side, more) = (e.axis(), 1 - l.end(), &mores[l.edge()]);
                    if more.q0 != 0 && !(e.falls && (more.q0 > 0) == (side == 0)) {
                        let q0 = i64::from(more.q0);
                        f.like[0] += i64::from(e.q) * q0;
                        f.like[1] += q0 * q0;
                    }
                    f.pass(axis, side, e.falls, e.q, [e.u, more.u0]);
                    if e.falls {
                        continue;
                    }
                    let other = far(l, e);
                    let there = &nodes[other];
                    f.rims += u8::from(there.endless());
                    let along = 1 - axis;
                    let (own, u) = (speeds[n][along][0], speeds[other][along]);
                    let comes = if side == 0 { e.q } else { -e.q }.max(0);
                    f.turn(along, comes + mixed(deep(e, node, there), own, u[0]) as i32, u);
                }
                let (now, more) = f.stream();
                *s = now;
                *nature = more.unwrap_or(*nature);
            }
        });
    }

    /// New speeds, and what they would carry. Returns the edges that water
    /// falls from.
    /// (`again`: of the quick ones, for the second time.)
    fn push(&mut self, net: &mut Net, quick: &Quick, again: bool) -> Vec<u32> {
        #[derive(Default)]
        struct Noted {
            pouring: Vec<u32>,
            felt: Vec<(u32, Felt)>,
        }
        let Net { nodes, edges, mores, courses, gives, live, .. } = net;
        let through = if again { Over::Marked(&quick.edges) } else { Over::Busy(live) };
        let (streams, natures, jolt) = (&self.streams, &self.natures, self.jolt);
        let past = |n: u32| {
            let s = &streams[n as usize];
            (s, s.more.then(|| &natures[n as usize]))
        };
        let noted = blocks(through, edges, gives, |from, edges, gives| {
            let mut noted = Noted::default();
            let mut lot = Lot::new();
            let step = |lot: &mut Lot, edges: &mut [Edge], gives: &mut [[i32; 2]]| {
                lot.step(|at, u, q| {
                    let (i, parts) = (at as usize - from, quick.parts(at as usize));
                    let units = if parts == 1 { q } else { q / parts };
                    let e = &mut edges[i];
                    (e.u, e.q, e.falls) = (u, units * parts, false);
                    gives[i] = [-units, units];
                });
            };
            for i in 0..edges.len() {
                let (at, e) = (from + i, &mut edges[i]);
                if !through.takes(at) || !e.live() {
                    continue;
                }
                let (a, b, parts) = (&nodes[e.a as usize], &nodes[e.b as usize], quick.parts(at));
                let (sa, sb) = (past(e.a), past(e.b));
                // (water at rest is taken to go with the ground)
                let jolt = if a.awake() && b.awake() { jolt[e.axis()] / parts as f32 } else { 0.0 };
                if e.is_dry(a, b) {
                    (e.u, e.q) = (0.0, 0);
                    gives[i] = [0; 2];
                    continue;
                }
                if let Some(o) = e.plain(a, b, [sa, sb], parts, jolt) {
                    if lot.add(at as u32, &o) {
                        step(&mut lot, edges, gives);
                    }
                    continue;
                }
                let more = if e.more { &mores[at] } else { &More::NONE };
                let run = e.run(more, a, b, [sa, sb], &courses[at], parts, jolt);
                if more.grip > 0.0 {
                    noted.felt.push((at as u32, run.felt));
                }
                let units = run.q / parts;
                gives[i] = [-units, units];
                if run.falls {
                    // it flies first: only its giver has it less, and a
                    // river goes on over its ledge by itself (`Water::feed`)
                    let endless = if units > 0 { a } else { b }.endless();
                    gives[i] = if endless { [0; 2] } else { gives[i].map(|v| v.min(0)) };
                    if !endless && units != 0 {
                        noted.pouring.push(at as u32);
                    }
                }
                (e.u, e.q, e.falls) = (run.u, units * parts, run.falls);
            }
            step(&mut lot, edges, gives);
            noted
        });
        let mut pouring = vec![];
        for n in noted {
            pouring.extend(n.pouring);
            for (e, now) in n.felt {
                self.felt.entry(e).and_modify(|felt| *felt = felt.and(now)).or_insert(now);
            }
        }
        pouring
    }

    /// Sum up what every column gets and gives (`sums`). One that would run
    /// dry gives each way out its share of what it has. (In the second half
    /// of a step, of what the edges leave it that went a whole one: that has
    /// come where it goes.) Returns all that goes from one to another.
    fn share(net: &mut Net, quick: &Quick, sums: &mut [i32], again: bool) -> i64 {
        #[derive(Default)]
        struct Noted {
            short: Vec<(u32, i64, i64)>,
            moved: i64,
        }
        let Net { nodes, edges, gives, busy, .. } = net;
        let all = &*gives;
        let noted = pass(
            if again { Over::Marked(&quick.nodes) } else { Over::Busy(busy) },
            sums,
            |n, _, noted: &mut Noted| {
                let node = &nodes[n];
                if !node.busy() {
                    return None;
                }
                let (mut sum, mut out, mut kept) = (0, 0, 0);
                for l in &node.links {
                    let units = all[l.edge()][l.end()];
                    sum += units;
                    out -= units.min(0);
                    if again && units < 0 && quick.parts(l.edge()) == 1 {
                        kept -= units;
                    }
                }
                noted.moved += i64::from(sum + out);
                let (out, has) = (i64::from(out - kept), i64::from(node.vol) - i64::from(kept));
                if out > has && !node.endless() {
                    noted.short.push((n as u32, has, out));
                }
                Some(sum)
            },
            |to, sum| *to = sum,
        );
        let mut moved = noted.iter().map(|n| n.moved).sum();
        for (n, has, out) in noted.into_iter().flat_map(|n| n.short) {
            for l in &nodes[n as usize].links {
                let e = &mut edges[l.edge()];
                let g = &mut gives[l.edge()];
                let units = g[l.end()];
                let parts = quick.parts(l.edge());
                if units < 0 && (!again || parts > 1) {
                    let less = (i64::from(units) * has / out) as i32;
                    g[l.end()] = less;
                    sums[n as usize] += less - units;
                    if g[1 - l.end()] > 0 {
                        g[1 - l.end()] = -less;
                        sums[e.other(n) as usize] -= less - units;
                        moved -= i64::from(less - units);
                    }
                    e.q = if l.end() == 0 { -less } else { less } * parts;
                }
            }
        }
        moved
    }

    /// The water goes where it is carried. Returns what natural water gave.
    fn carry(net: &mut Net, quick: &Quick, sums: &[i32], again: bool) -> i64 {
        let Net { nodes, busy, .. } = net;
        let gave = pass(
            if again { Over::Marked(&quick.nodes) } else { Over::Busy(busy) },
            nodes,
            |n, node, nature: &mut i64| {
                if !node.busy() {
                    return None;
                }
                if node.endless() {
                    *nature -= i64::from(sums[n]);
                    return None;
                }
                let vol = node.vol + sums[n];
                Some((vol, node.basin().surface(vol)))
            },
            |node, (vol, level)| {
                node.still = (level - node.level).abs() < 0.1 * QUIET && (node.still || !again);
                (node.vol, node.level) = (vol, level);
            },
        );
        gave.into_iter().sum()
    }

    /// Find what woke and what came to rest.
    fn stirred(net: &mut Net, rough: f32) -> Stirred {
        let (edges, courses, mores) = (&net.edges, &net.courses, &net.mores);
        let rest = pass(
            Over::Busy(&net.busy),
            &mut net.nodes,
            |n, node, rest: &mut Vec<(u32, State)>| {
                if !node.awake() {
                    return None;
                }
                let ways = || node.links.iter().map(|&l| (l, &edges[l.edge()]));
                let at_base = node.at_base();
                let calm = node.still && (at_base || !node.runs) && ways().all(|(l, e)| (e.u - if e.more { mores[l.edge()].u0 } else { 0.0 }).abs() < QUIET_MS);
                let calm = if calm { node.calm.saturating_add(1) } else { 0 };
                // (a ledge goes on being looked after: its water is on the way)
                let steady = node.natural()
                    && (node.level - node.lain).abs() < STEADY
                    && ways().all(|(l, e)| (e.u - courses[l.edge()].since).abs() < STEADY_MS && !(e.falls && e.q != 0 && (e.q > 0) == (l.end() == 0)));
                let steady = if steady { node.steady.saturating_add(1) } else { 0 };
                if (calm >= REST || steady >= STEADY_FOR) && node.top() == node.shown {
                    let state = match () {
                        () if calm < REST => State::Steady,
                        () if at_base => State::Rim,
                        () => State::Still,
                    };
                    rest.push((n as u32, state));
                }
                let lain = (node.natural() && steady == 0).then_some(node.level);
                // (most of a flood was no calmer before: nothing to write)
                ((calm, steady) != (node.calm, node.steady) || lain.is_some()).then_some((calm, steady, lain))
            },
            |node, (calm, steady, lain)| {
                (node.calm, node.steady) = (calm, steady);
                node.lain = lain.unwrap_or(node.lain);
            },
        );
        let nodes = &net.nodes;
        let wake = pass(
            Over::Busy(&net.live),
            &mut net.courses,
            |i, rests, wake: &mut Vec<u32>| {
                let e = &edges[i];
                // (at a fall the air is between them)
                if e.at_rim() && !e.falls {
                    let (a, b) = (&nodes[e.a as usize], &nodes[e.b as usize]);
                    let (far, near, n) = if a.awake() { (b, a, e.b) } else { (a, b, e.a) };
                    if far.feels(near, (e.u - rests.u).abs(), a.level - b.level - rests.head, rough) {
                        wake.push(n);
                    }
                }
                Some(e.u).filter(|u| (u - rests.since).abs() >= STEADY_MS)
            },
            |course, u| course.since = u,
        );
        Stirred { wake: wake.concat(), rest: rest.concat() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{STONE, WATER};
    use crate::sim::{Command, Sim};
    use crate::world::EditShape;
    use glam::IVec3;

    /// A trough of 40 by 3 columns, a third of it filled 20 cells deep and
    /// the rest 2.
    fn trough() -> Sim {
        let mut world = World::with_chunks(IVec3::new(11, 2, 2));
        world.fill_box(IVec3::ZERO, IVec3::new(336, 40, 40), STONE);
        world.fill_box(IVec3::new(8, 8, 8), IVec3::new(328, 40, 32), crate::world::AIR);
        let mut sim = Sim::new(world);
        for (op_id, from, to, deep) in [(1, 8, 112, 20), (2, 112, 328, 2)] {
            let shape = EditShape::Box { min: IVec3::new(from, 8, 8), max: IVec3::new(to, 8 + deep, 32) };
            sim.submit(Command::Edit { op_id, shape, material: WATER });
        }
        sim.step();
        sim
    }

    /// Openings that are worked out many at a time come to the same as each by
    /// itself, whatever the water beside them does.
    #[test]
    fn plain_water_in_lots_runs_like_any_other() {
        let sim = trough();
        let net = &sim.water.net;
        let edge = net.edges.iter().find(|e| e.live()).expect("the trough has water in it");
        let mut rng = crate::rng::Rng::new(0x5EA);
        let mut one = |least: f32, most: f32| least + (most - least) * rng.f32();
        let (mut lot, mut want, mut all, mut fast) = (Lot::new(), vec![], 0, 0);
        for _ in 0..200_000 {
            let mut e = edge.clone();
            let sill = e.gap.sill as f32;
            e.gap.top = if one(0.0, 1.0) < 0.7 { SKY } else { e.gap.sill + one(1.0, 40.0) as i32 };
            e.gap.width = one(1.0, 8.0).round();
            e.u = one(-4.0, 4.0);
            let mut end = |of: u32, up: f32| {
                let mut n = net.nodes[of as usize].clone();
                n.base = f32::NAN;
                let most = if one(0.0, 1.0) < 0.5 { 6.0 } else { 200.0 };
                n.level = sill + one(-7.0, most);
                n.vol = if one(0.0, 1.0) < 0.1 { 0 } else { 1000 };
                n.shut = one(-1.0, 0.8).max(0.0);
                let mut s = Stream::default();
                let deep = (n.level - sill).max(0.0);
                let units = |u: f32| carried(u, deep, 8.0).trunc();
                for v in s.pace.iter_mut().zip(&mut s.flow).flat_map(|(p, f)| p.iter_mut().zip(f)) {
                    *v.0 = one(-3.0, 3.0);
                    *v.1 = units(*v.0);
                }
                (s.turned, s.turned_u) = ([0; 2].map(|_| units(one(0.0, 1.0))), [0; 2].map(|_| one(-3.0, 3.0)));
                (n, s, up)
            };
            let (a, b) = (end(e.a, 1.0), end(e.b, -1.0));
            let parts = 1 + i32::from(one(0.0, 1.0) < 0.3);
            let jolt = if one(0.0, 1.0) < 0.5 { one(-0.2, 0.2) } else { 0.0 };
            let past = [(&a.1, None), (&b.1, None)];
            let Some(o) = e.plain(&a.0, &b.0, past, parts, jolt) else { continue };
            want.push(e.run(&More::NONE, &a.0, &b.0, past, &Course::made(&e, &More::NONE, &a.0, &b.0), parts, jolt));
            if lot.add(want.len() as u32 - 1, &o) {
                lot.step(|i, u, q| {
                    let run = &want[i as usize];
                    assert!((u - run.u).abs() < 1e-3 * (1.0 + u.abs()), "{u} and {} m/s", run.u);
                    assert!((q - run.q).abs() <= 2 + q.abs() / 500, "{q} and {} units", run.q);
                    all += 1;
                    fast += i32::from(u.abs() > 1.0);
                });
            }
        }
        assert!(all > 50_000 && fast > all / 10, "{all} were compared, {fast} of them ran");
    }

    /// A step in two halves takes the water as far as a whole one, where it
    /// is deep and where a column has little to give, and where only some of
    /// it goes in halves.
    #[test]
    fn two_half_steps_are_one_step() {
        let run = |halves: &(dyn Fn(i32) -> bool + Sync)| {
            let mut sim = trough();
            let water = &mut *sim.water;
            for _ in 0..40 {
                let net = &water.net;
                water.flow.quick.fast.pick(&net.live, &net.edges, |_, e, (): &mut ()| e.live() && halves(net.nodes[e.a as usize].col.0));
                water.flow.steps(&mut water.net);
            }
            let mut along = [0; 42];
            water.net.awake(|_, n| Some((n.col.0, n.vol))).into_iter().for_each(|(x, vol)| along[x as usize] += i64::from(vol));
            along
        };
        let whole = run(&|_| false);
        let all: i64 = whole.iter().sum();
        let started = |x: i32| if x < 14 { 20 } else { 2 } * 3 * 64 * i64::from(PART);
        let moved: i64 = whole.iter().zip(1..).map(|(v, x)| (v - started(x)).abs()).sum();
        assert!(moved > all / 4, "{moved} of {all} units went anywhere");
        for (what, halves) in [("all", run(&|_| true)), ("from 1.2 to 2 m", run(&|x| (12..20).contains(&x))), ("here and there", run(&|x| x % 7 == 0))] {
            assert_eq!(all, halves.iter().sum::<i64>(), "{what}");
            let apart: i64 = whole.iter().zip(&halves).map(|(a, b)| (a - b).abs()).sum();
            assert!(apart < moved / 20, "{what}: {apart} of {moved} units are elsewhere");
        }
    }
}
