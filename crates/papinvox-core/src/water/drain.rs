//! Holes that stand under water.
//!
//! Water that is shallow beside a hole pours over its rim, and there is air
//! over the hole all the way down. Where the water stands deeper than the
//! hole can take what comes over the rim, it closes over it: it stands over
//! the hole as it does over the ground, and runs out of it from below, as
//! much as its weight presses through ([`Drain::lets`]). Shut the hole, and
//! there is water over it already.
//!
//! So the columns of such a hole are cut in two at the layer over it. The
//! upper part is a node like any other, with the water round the hole beside
//! it; what lies under it goes on as it was. What the upper parts let through
//! falls from the rim of the hole, and is never more than there is room for
//! under it. When the water has run off, or there is no such room left, the
//! two are one again.

use super::fall::{column_of, Air, Sheet};
use super::flow::{Pour, FILM, LIP};
use super::ground::{beside, Column, Ground, Hole, OPEN, SIDES};
use super::net::{Edge, Net, Node};
use super::{River, Water, PART};
use crate::fasthash::FastSet;
use crate::physics::GRAVITY_MS2 as G;
use crate::sim::DT;
use crate::world::{World, BRICK};
use crate::VOXEL_M;
use glam::IVec3;

/// How deep water beside a hole stands when it closes over it, against
/// [`Hole::room`]: there as much comes over the rim (1.705 h^1.5) as the hole
/// lets through (0.6 (2 g h)^0.5).
pub(crate) const DROWNS: f32 = 1.56;
/// How deep it still stands when the hole comes free. (Less: where the water
/// closes over a hole it is drawn down to 4/9 of its depth for a moment.)
const FREES: f32 = 0.6;

/// A hole that stands under water.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Drain {
    /// The layer over it: the foot of the water there.
    pub sill: i32,
    /// See [`Hole::room`].
    pub room: f32,
    /// Its columns in order, and the cells of the hole that each lets water
    /// through.
    pub over: Vec<(Column, f32)>,
}

/// How a hole comes to be under water no longer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum End {
    /// Hardly any is left round it.
    Free,
    /// There is no room for water left under it.
    Flooded,
}

impl Drain {
    /// How fast water comes out of a hole that it stands over `depth` cells
    /// deep, m/s.
    fn jet(depth: f32) -> f32 {
        (2.0 * G * depth.max(0.0) * VOXEL_M).sqrt()
    }

    /// Units a tick that `cells` of a hole let through then: the jet draws in
    /// to 0.6 of them.
    fn lets(cells: f32, depth: f32) -> f32 {
        0.6 * Self::jet(depth) * (DT as f32 / VOXEL_M) * cells * PART as f32
    }

    fn has(&self, c: Column) -> bool {
        self.over.binary_search_by_key(&c, |o| o.0).is_ok()
    }

    /// The water over it, and the node under it, column by column.
    fn halves<'a>(&'a self, net: &'a Net) -> impl Iterator<Item = (u32, u32)> + 'a {
        let at = move |c: Column, y: i32| net.find(c, y).expect("both halves of a cut column are in the net");
        self.over.iter().map(move |&(c, _)| (at(c, self.sill), at(c, self.sill - 1)))
    }

    /// The edges that lead over its rim, whether that is from their low side,
    /// and how deep the water stands on the ground there, cells.
    fn rim<'a>(&'a self, net: &'a Net) -> impl Iterator<Item = (u32, bool, f32)> + 'a {
        self.halves(net).flat_map(move |(over, _)| {
            net.nodes[over as usize].links.iter().filter_map(move |l| {
                let far = &net.nodes[net.edges[l.edge()].other(over) as usize];
                (!self.has(far.col)).then(|| (l.edge() as u32, l.end() == 1, far.level - self.sill as f32))
            })
        })
    }

    /// How many units there is still room for under it, but for what is on
    /// its way down there (it left the rim at `rim`).
    fn left(&self, net: &Net, air: &Air, rim: &[(u32, bool, f32, f32)]) -> i64 {
        let sheets = rim.iter().filter_map(|&(e, up, ..)| air.sheets.get(&net.lip(e, up)));
        let loose = air.loose.iter().filter(|s| self.has(column_of(s.from)) && (s.from.y - self.sill as f32).abs() < BRICK as f32);
        let room = |(_, under): (u32, u32)| {
            let node = &net.nodes[under as usize];
            i64::from(node.units_to(self.sill as f32)) - i64::from(node.vol)
        };
        self.halves(net).map(room).sum::<i64>() - sheets.chain(loose).map(Sheet::units).sum::<i64>()
    }

    /// Let run out what does in a tick. It falls from the rim.
    pub(crate) fn run(&self, net: &mut Net, air: &Air, pours: &mut Vec<Pour>) {
        let rim: Vec<_> = self.rim(net).filter(|r| r.2 > FILM).map(|(e, up, depth)| (e, up, depth, net.edges[e as usize].gap.width)).collect();
        let lanes: f32 = rim.iter().map(|r| r.3).sum();
        if rim.is_empty() {
            return;
        }
        // (no more than finds room there: else that would all be on top of
        // it when the two are one again, and leap up)
        let lets: Vec<(u32, f32)> =
            self.halves(net).zip(&self.over).map(|((n, _), o)| (n, Self::lets(o.1, net.nodes[n as usize].level - self.sill as f32))).collect();
        let share = (self.left(net, air, &rim).max(0) as f32 / lets.iter().map(|l| l.1).sum::<f32>().max(1.0)).min(1.0);
        let mut all = 0;
        for (n, units) in lets {
            let node = &mut net.nodes[n as usize];
            let units = ((share * units) as i32).min(node.vol);
            node.vol -= units;
            node.settle();
            all += units;
        }
        let (mut sum, mut given) = (0.0, 0);
        for (edge, up, depth, width) in rim {
            sum += width;
            let units = (f64::from(all) * f64::from(sum / lanes)) as i32 - given;
            given += units;
            // (as fast as takes it over the rim at that depth)
            let speed = Self::lets(self.room, depth) / super::flow::carried(1.0, depth, 1.0);
            pours.push(Pour { edge, units, speed: if up { speed } else { -speed }, down: Self::jet(depth), depth });
        }
    }

    /// Has it come to its end?
    fn ends(&self, net: &Net) -> Option<End> {
        if net.full(self.halves(net).map(|h| h.1), self.sill) {
            return Some(End::Flooded);
        }
        let deep = self.rim(net).map(|r| r.2).fold(0.0, f32::max);
        (deep < FREES * self.room).then_some(End::Free)
    }
}

impl Net {
    /// Is there no room left for water in all these columns together, up to
    /// layer `sill`? (Not in one of them: what comes down does so in some
    /// more than in others.)
    fn full(&self, under: impl Iterator<Item = u32>, sill: i32) -> bool {
        let left = |n: u32| {
            let node = &self.nodes[n as usize];
            i64::from(node.units_to(sill as f32 - 0.5)) - i64::from(node.vol)
        };
        under.map(left).sum::<i64>() <= 0
    }

    /// Between two columns of `d` the water goes on as fast as both parts of
    /// it do together, by how deep they are: the momentum stays what it was.
    /// (What runs by under the hole would else set all of it going.)
    fn run_together(&mut self, d: &Drain) {
        let deep = |net: &Net, a: u32, b: u32, sill: i32| (net.nodes[a as usize].level.max(net.nodes[b as usize].level) - sill as f32).max(0.0);
        for (over, under) in d.halves(self).collect::<Vec<_>>() {
            let within = |e: &Edge| e.a == over && d.has(self.nodes[e.b as usize].col);
            let edges: Vec<(u32, f32)> =
                self.nodes[over as usize].links.iter().map(|l| &self.edges[l.edge()]).filter(|e| within(e)).map(|e| (e.b, e.u)).collect();
            for (far, u) in edges {
                let above = deep(self, over, far, d.sill);
                let below = self.find(self.nodes[far as usize].col, d.sill - 1).expect("a cut column");
                for l in self.nodes[under as usize].links.clone() {
                    let e = &self.edges[l.edge()];
                    if e.other(under) == below && e.gap.top >= d.sill {
                        let depth = deep(self, under, below, e.gap.sill).min((d.sill - e.gap.sill) as f32);
                        self.edges[l.edge()].u = (u * above + e.u * depth) / (above + depth).max(1.0);
                    }
                }
            }
        }
    }

    /// Water closes over the hole under layer `sill`: cut its columns in two.
    /// (`bare`: the columns, in order, whose own water is yet to be put in.)
    /// Returns the nodes over the hole and the ones round it. None: there is
    /// no hole for it to stand over, or water up to it from below.
    fn close_over(&mut self, ground: &mut Ground, sill: i32, hole: &Hole, bare: &[Column]) -> Option<Vec<u32>> {
        let mut cut = vec![];
        for &(c, cells) in hole.at.iter().filter(|h| h.1 >= OPEN) {
            let n = match self.find(c, sill - 1) {
                Some(n) => n,
                None if bare.binary_search(&c).is_ok() => self.bare(ground, c, sill - 1)?,
                None => self.node_at(ground, c, sill - 1)?,
            };
            let span = self.nodes[n as usize].span;
            // (nearly up to the rim, it is ground like that round the hole)
            if span.hi <= sill || span.lo as f32 > sill as f32 - LIP {
                continue;
            }
            cut.push((c, cells, n));
        }
        if self.full(cut.iter().map(|k| k.2), sill) {
            return None;
        }
        cut.sort_unstable_by_key(|k| k.0);
        let (all, own) = (hole.cells() as f32, cut.iter().map(|k| k.1).sum::<u32>() as f32);
        let mut touched = vec![];
        for &(c, _, n) in &cut {
            self.part(n, |e| e.gap.sill >= sill, &mut touched);
            for i in 0..self.nodes[n as usize].links.len() {
                let gap = &mut self.edges[self.nodes[n as usize].links[i].edge()].gap;
                gap.top = gap.top.min(sill);
            }
            let node = &mut self.nodes[n as usize];
            // (some of it may stand higher than the hole already)
            let more = (node.vol - node.units_to(sill as f32)).max(0);
            node.vol -= more;
            let hi = std::mem::replace(&mut node.span.hi, sill);
            node.settle();
            node.known = node.known.min(sill);
            let shown = node.shown;
            node.shown = shown.min(sill);
            let mut over = Node::new(c, ground.measured(c, sill, hi));
            // (what the cells there show, until it is brought up to date)
            over.shown = if shown > sill { shown } else { ground.natural_water(c, over.span).map_or(sill, |w| w.0) };
            over.vol = more;
            over.settle();
            touched.push(self.insert(over));
        }
        self.drains.push(Drain { sill, room: hole.room(), over: cut.iter().map(|&(c, cells, _)| (c, cells as f32 * all / own)).collect() });
        Some(touched)
    }

    /// The two parts of the columns of `d`, that is no longer one of the
    /// drains, are one again. Returns the nodes to look at again, and what
    /// stood over the hole: units, and up to where it was shown.
    fn open_up(&mut self, d: &Drain) -> (Vec<u32>, Vec<(u32, i32, i32)>) {
        let (mut touched, mut had) = (vec![], vec![]);
        self.run_together(d);
        for (over, under) in d.halves(self).collect::<Vec<_>>() {
            self.part(over, |_| true, &mut touched);
            // (its openings go on over the hole)
            self.part(under, |e| e.gap.top >= d.sill, &mut touched);
            let Node { span, vol, shown, .. } = self.nodes[over as usize];
            self.remove(&[over]);
            touched.retain(|&n| n != over);
            let node = &mut self.nodes[under as usize];
            node.span.hi = span.hi;
            node.known = i32::MIN;
            node.settle();
            touched.push(under);
            had.push((under, vol, shown));
        }
        (touched, had)
    }

    /// Cut the edges of node `n` that `which` picks out. What comes in their
    /// place takes up their speed, and the nodes behind them (put in
    /// `touched`) look for their openings again.
    fn part(&mut self, n: u32, which: impl Fn(&Edge) -> bool, touched: &mut Vec<u32>) {
        let gone: Vec<u32> = self.nodes[n as usize].links.iter().map(|l| l.edge() as u32).filter(|&e| which(&self.edges[e as usize])).collect();
        for e in gone {
            let far = self.edges[e as usize].other(n);
            self.remember(e);
            self.cut(e);
            self.nodes[far as usize].known = i32::MIN;
            touched.push(far);
        }
    }
}

impl Water {
    /// `units` of water stood on layer `y` of column `c`, and the ground
    /// under it has gone. Where that left a hole it closes over, it goes on
    /// standing there; else it falls. (`bare`, `at`: as for [`Net::fill`]
    /// and [`Net::close_over`]; `before`: the columns that had water over a
    /// hole until now; `wide`: where there is no hole but open air, as far as
    /// that is known.)
    pub(super) fn left_hanging(&mut self, ground: &mut Ground, (c, y, units): (Column, i32, i64), from: &mut Hanging, at: &mut Vec<u32>) {
        if let Some((sill, hole)) = ground.opened(c, y, &mut from.wide) {
            let depth = units as f32 / (BRICK * BRICK * PART) as f32;
            let least = if from.before.contains(&c) { FREES } else { DROWNS };
            if depth > least * hole.room() && !self.made_to_fall(c, sill, &hole) {
                if let Some(touched) = self.net.close_over(ground, sill, &hole, &from.bare) {
                    at.extend(touched);
                    let over = self.net.find(c, sill).expect("it was just put there");
                    let node = &mut self.net.nodes[over as usize];
                    if node.span.lo == sill {
                        node.vol += units as i32;
                        node.settle();
                        return;
                    }
                }
            }
        }
        self.let_fall(c, y, units);
    }

    /// Does a river come down this hole in the land as made?
    fn made_to_fall(&self, c: Column, sill: i32, hole: &Hole) -> bool {
        let falls = |r: &River| hole.at.iter().flat_map(|h| SIDES.map(|s| beside(h.0, s))).chain([c]).any(|c| r.falls(c).any(|v| v.sill == sill));
        self.river.as_ref().is_some_and(falls)
    }

    /// See to the holes under water after a step: which are so no longer, and
    /// which have come to be.
    pub(super) fn tend_drains(&mut self, world: &World, ground: &mut Ground) {
        let ends: Vec<Option<End>> = self.net.drains.iter().map(|d| d.ends(&self.net)).collect();
        if ends.iter().any(Option::is_some) {
            let mut touched = vec![];
            for (d, end) in std::mem::take(&mut self.net.drains).into_iter().zip(ends) {
                match end {
                    Some(end) => self.free(&d, end, &mut touched),
                    None => self.net.drains.push(d),
                }
            }
            self.look_again(world, touched);
        }
        for (c, sill) in self.flow.drowned() {
            // (another part of its rim may have told already)
            if self.net.find(c, sill).is_some_and(|n| self.net.nodes[n as usize].span.lo == sill) {
                continue;
            }
            let Ok(hole) = ground.hole(c, sill - 1) else { continue };
            if self.made_to_fall(c, sill, &hole) {
                continue;
            }
            if let Some(touched) = self.net.close_over(ground, sill, &hole, &[]) {
                self.look_again(world, touched);
            }
        }
    }

    /// The hole `d` is under water no longer.
    fn free(&mut self, d: &Drain, end: End, touched: &mut Vec<u32>) {
        let (near, had) = self.net.open_up(d);
        touched.extend(near);
        // What stands over a full hole presses the water under it into every
        // corner there: it runs to and fro no longer, and none that stands
        // over the hole drops into a trough of that. (The few units that are
        // too many or too few for it are shared out.)
        let room = |n: u32| self.net.nodes[n as usize].units_to(d.sill as f32);
        let rooms: Vec<i32> = had.iter().map(|h| room(h.0)).collect();
        let more: i64 = had.iter().zip(&rooms).map(|(h, &room)| i64::from(self.net.nodes[h.0 as usize].vol) - i64::from(room)).sum();
        let of = had.len() as i64;
        for (k, ((n, units, shown), room)) in had.into_iter().zip(rooms).enumerate() {
            let node = &mut self.net.nodes[n as usize];
            let c = node.col;
            self.stale.extend((d.sill.div_euclid(BRICK)..=(shown - 1).div_euclid(BRICK)).map(|by| IVec3::new(c.0, by, c.1)));
            match end {
                End::Flooded => {
                    let k = k as i64;
                    node.vol = room + units + (more * (k + 1) / of - more * k / of) as i32;
                    node.settle();
                }
                End::Free => self.let_fall(c, d.sill, i64::from(units)),
            }
        }
    }

    /// The water of these holes falls, for the land they are in goes.
    pub(super) fn free_all(&mut self, which: impl Fn(&Drain) -> bool) {
        let (gone, stay) = std::mem::take(&mut self.net.drains).into_iter().partition::<Vec<_>, _>(which);
        self.net.drains = stay;
        for d in gone {
            self.free(&d, End::Free, &mut vec![]);
        }
        self.net.settled();
    }

    /// The openings of these nodes changed: look for them, and step them.
    pub(super) fn look_again(&mut self, world: &World, mut of: Vec<u32>) {
        of.sort_unstable();
        of.dedup();
        // (in an order that no slab number enters)
        of.sort_by_key(|&n| self.net.nodes[n as usize].key());
        for &n in &of {
            let node = &self.net.nodes[n as usize];
            if node.vol > 0 || self.net.drains.iter().any(|d| d.sill == node.span.lo && d.has(node.col)) {
                self.nature += self.net.wake(n);
            }
        }
        of.retain(|&n| self.net.nodes[n as usize].awake());
        self.net.open_all(world, self.river.as_ref(), &of);
        self.net.settled();
        self.bodies.unsettle();
    }

    /// The land at the columns `at` changed: take the drains there apart, and
    /// add all their columns. (Their nodes are read again with the others:
    /// [`Water::left_hanging`] finds what has become of them.)
    pub(super) fn reopen(&mut self, at: &mut std::collections::BTreeSet<Column>) -> FastSet<Column> {
        let mut before = FastSet::default();
        loop {
            let near = |d: &Drain| d.over.iter().any(|&(c, _)| at.contains(&c) || SIDES.iter().any(|&s| at.contains(&beside(c, s))));
            let (hit, stay) = std::mem::take(&mut self.net.drains).into_iter().partition::<Vec<_>, _>(near);
            self.net.drains = stay;
            if hit.is_empty() {
                return before;
            }
            let own = hit.iter().flat_map(|d| d.over.iter().map(|o| o.0));
            before.extend(own.clone());
            at.extend(own);
        }
    }
}

/// What [`Water::left_hanging`] goes by.
#[derive(Default)]
pub(super) struct Hanging {
    pub bare: Vec<Column>,
    pub before: FastSet<Column>,
    pub wide: FastSet<(Column, i32)>,
}
