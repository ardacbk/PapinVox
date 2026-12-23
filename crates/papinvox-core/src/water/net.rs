//! The water as a net: a node for each upright span of a 10 cm column that
//! water stands in or may run into, an edge for each opening between two.
//!
//! Nodes sit in a slab and are looked up by column. No result depends on
//! their numbers or on the order they are visited in: whatever several
//! edges add to a node is a whole number.

use super::ground::{beside, Column, Gap, Ground, Span, SIDES, SKY};
use super::{layer_cells, River, Veil, PART};
use crate::fasthash::FastMap;
use crate::world::BRICK;
use glam::IVec3;
use std::collections::BTreeMap;

pub(crate) const NONE: u32 = u32::MAX;
/// `Node::next` of a slot not in use.
const DEAD: u32 = u32::MAX - 1;
/// Layers over its surface up to which a node's openings are looked for;
/// they are known half as far at least.
const AHEAD: i32 = 24;
/// The deepest water whose waves run at their true speed, m.
const FAST_DEPTH_M: f32 = 1.3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum State {
    /// Stepped.
    Awake,
    /// Lies still, or is dry.
    Still,
    /// Natural water, lying or running as the land was made with it. What
    /// it had when it was made is not counted, only what came to it since.
    Rim,
}

/// The room bodies take up in a column: from `foot` to `head`, cells, the
/// share `shut` of it. Water in the rest of it stands the higher, so its
/// level needs no knowledge of how deep they are in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stay {
    pub foot: f32,
    pub head: f32,
    pub shut: f32,
}

impl Stay {
    pub(crate) const NONE: Self = Self { foot: 0.0, head: 0.0, shut: 0.0 };
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub col: Column,
    pub span: Span,
    /// Water in it, units.
    pub vol: i32,
    /// The bodies in it.
    pub stay: Stay,
    /// Its surface, cells ([`Node::settle`]).
    pub level: f32,
    /// The same when it was laid to rest.
    pub lain: f32,
    /// Its surface in the land as made with water in it; NaN for any other.
    pub base: f32,
    /// Units it was made with: as many as there were cells of water. The
    /// span knows only its foot, so by that it would have been `spare` more.
    pub made: i32,
    pub spare: i32,
    /// A river runs through it. At rest it takes and gives any amount.
    pub runs: bool,
    /// The layer over the highest one shown as water (the span's foot: none).
    pub shown: i32,
    /// Its openings are known up to this layer (`i32::MIN`: not looked).
    pub known: i32,
    pub state: State,
    /// Woken from the rim, and its falls have yet to be taken over.
    pub fresh: bool,
    /// Woken or laid to rest since the last step: it is in [`Net::woken`].
    pub stirred: bool,
    /// It is in [`Net::awake`] (until the next [`Net::refresh`] also when it
    /// was laid to rest).
    listed: bool,
    /// Steps it has been at rest.
    pub calm: u16,
    /// Edges at this node.
    pub links: Vec<u32>,
    /// The natural falls that come down on it, each with its ledge.
    pub feeds: Vec<(Column, Veil)>,
    /// The next span in the same column.
    next: u32,
}

impl Node {
    pub(crate) fn new(col: Column, span: Span) -> Self {
        Self {
            col,
            span,
            vol: 0,
            stay: Stay::NONE,
            level: span.lo as f32,
            lain: span.lo as f32,
            base: f32::NAN,
            made: 0,
            spare: 0,
            runs: false,
            shown: span.lo,
            known: i32::MIN,
            state: State::Still,
            fresh: false,
            stirred: false,
            listed: false,
            calm: 0,
            links: vec![],
            feeds: vec![],
            next: NONE,
        }
    }

    /// Units in one layer.
    pub(crate) fn layer(&self) -> i32 {
        self.span.area * PART
    }

    /// The surface that `v` units stand up to. Water pressed into a full
    /// span stands in a narrow pipe over it: that is its pressure. The pipe
    /// is as wide as keeps a pressure wave no faster than a step can carry.
    pub(crate) fn surface(&self, v: i32) -> f32 {
        let (s, span) = (&self.stay, &self.span);
        let up = self.by_span(v) / self.layer() as f32;
        let mut fill = up;
        if s.shut > 0.0 {
            let below = span.fill(s.foot);
            let (tall, free) = (span.fill(s.head) - below, 1.0 - s.shut);
            if up > below {
                fill = if up - below <= tall * free { below + (up - below) / free } else { up + tall * s.shut };
            }
        }
        let level = span.level(fill);
        let top = span.hi as f32;
        if span.hi >= SKY || level <= top {
            return level;
        }
        let pipe = ((top - span.floor).max(0.5) * crate::VOXEL_M / FAST_DEPTH_M).clamp(0.02, 1.0);
        top + (level - top) / pipe
    }

    /// Units that stand up to `level` in it.
    pub(crate) fn units_to(&self, level: f32) -> i32 {
        let (s, span) = (&self.stay, &self.span);
        let up = span.fill(level.min(span.hi as f32));
        let taken = if s.shut == 0.0 { 0.0 } else { (up.min(span.fill(s.head)) - span.fill(s.foot)).max(0.0) * s.shut };
        let units = (up - taken) * self.layer() as f32;
        let made = self.made + self.spare;
        if units >= made as f32 {
            units.round() as i32 - self.spare
        } else {
            (units * (self.made as f32 / made as f32)).round() as i32
        }
    }

    /// Units that would stand as high as `v` do, had the span no more in it
    /// than its foot shows.
    fn by_span(&self, v: i32) -> f32 {
        if v >= self.made {
            (v + self.spare) as f32
        } else {
            v as f32 * ((self.made + self.spare) as f32 / self.made as f32)
        }
    }

    pub(crate) fn settle(&mut self) {
        self.level = self.surface(self.vol);
    }

    /// What of its water is in the ledger.
    pub(crate) fn counted(&self) -> i64 {
        i64::from(self.vol) - if self.state == State::Rim { i64::from(self.made) } else { 0 }
    }

    pub(crate) fn natural(&self) -> bool {
        !self.base.is_nan()
    }

    /// Layer over the highest one to show as water.
    pub(crate) fn top(&self) -> i32 {
        let s = &self.span;
        // (a quarter of its lowest layer is enough)
        if self.vol as f32 <= 0.25 * s.fill(s.lo as f32 + 1.0) * self.layer() as f32 {
            return s.lo;
        }
        (self.level.round() as i32).clamp(s.lo + 1, s.hi)
    }

    /// Order of nodes that no slab number enters.
    pub(crate) fn key(&self) -> (i32, i32, i32) {
        (self.col.0, self.col.1, self.span.lo)
    }

    /// Middle of the column, cells.
    pub(crate) fn middle(&self) -> (f32, f32) {
        let half = BRICK as f32 * 0.5;
        ((self.col.0 * BRICK) as f32 + half, (self.col.1 * BRICK) as f32 + half)
    }
}

/// An opening between two nodes; `a` lies on its low side along `axis`.
#[derive(Clone, Debug)]
pub(crate) struct Edge {
    pub a: u32,
    pub b: u32,
    pub axis: usize,
    pub gap: Gap,
    /// Speed of the water through it from `a` to `b`, m/s, and what goes
    /// through in a tick at the pace of the last step, units.
    pub u: f32,
    pub q: i32,
    /// Its speed before the last step, and the one the forces on it led to
    /// (what the bodies in it felt; NaN: there was no water in it).
    pub was: f32,
    pub felt: f32,
    /// The same in the land as made (a river's current).
    pub u0: f32,
    pub q0: i32,
    /// What keeps a river's current as it is, m/s a step: the fall of its
    /// bed is less than a cell from one bend to the next. NaN: to be found.
    pub push: f32,
    /// How much faster than elsewhere water may run through it (over a
    /// ledge of a river: how well that lets it over), and the head that the
    /// ledge holds back, m^1.5.
    pub weir: f32,
    pub held: f32,
    /// The water behind it is so low that it falls.
    pub falls: bool,
    /// How much of it gets through the hole it falls down ([`Ground::hole`]).
    /// NaN: not looked, or it is too shallow to matter.
    pub hole: f32,
    /// Hold of bodies on the water in it, as a share a step, and the speed
    /// along it, m/s, that they hold it at.
    pub grip: f32,
    pub haul: f32,
}

impl Edge {
    pub(crate) fn other(&self, n: u32) -> u32 {
        if self.a == n {
            self.b
        } else {
            self.a
        }
    }
}

/// The natural water that a span held before the land there changed, for
/// when that is as it was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Once {
    pub area: i32,
    pub floor: f32,
    pub base: f32,
    pub made: i32,
    pub spare: i32,
}

#[derive(Default)]
pub(crate) struct Net {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    free_nodes: Vec<u32>,
    free_edges: Vec<u32>,
    columns: FastMap<Column, u32>,
    pub awake: Vec<u32>,
    /// Edges with an awake node.
    pub live: Vec<u32>,
    /// `awake` or an edge of it changed: `live` is out of date.
    stale: bool,
    /// Nodes that were woken or laid to rest since the last step (and
    /// slots that are no longer theirs: [`Node::stirred`] tells).
    woken: Vec<u32>,
    /// The natural water of spans whose land has changed since, by their
    /// key: the area and the floor they had, and its surface. When the land
    /// is as it was again, so is the water ([`Net::recall`]).
    pub once: BTreeMap<(i32, i32, i32), Once>,
    gaps: Vec<(i32, i32)>,
    /// Speed of the edges that were there before the land around them was
    /// read again, by axis, column on the low side and sill.
    past: FastMap<(usize, Column, i32), f32>,
}

impl Net {
    pub(crate) fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// Nodes in use, in slab order.
    pub(crate) fn all(&self) -> impl Iterator<Item = (u32, &Node)> {
        self.nodes.iter().enumerate().filter(|(_, n)| n.next != DEAD).map(|(i, n)| (i as u32, n))
    }

    /// Nodes in use by their key.
    pub(crate) fn sorted(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.all().map(|(i, _)| i).collect();
        out.sort_unstable_by_key(|&i| self.nodes[i as usize].key());
        out
    }

    /// Edges in use by the keys of their nodes and their sill.
    pub(crate) fn sorted_edges(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.all().flat_map(|(i, n)| n.links.iter().copied().filter(move |&e| self.edges[e as usize].a == i)).collect();
        out.sort_unstable_by_key(|&e| self.edge_key(e));
        out
    }

    /// What tells an edge from every other, whatever its number: the keys of
    /// its nodes round its axis, and its sill.
    pub(crate) fn edge_key(&self, e: u32) -> impl Ord + std::fmt::Debug + use<> {
        let e = &self.edges[e as usize];
        (self.nodes[e.a as usize].key(), e.axis, self.nodes[e.b as usize].key(), e.gap.sill)
    }

    /// The nodes of a column.
    pub(crate) fn spans(&self, c: Column) -> impl Iterator<Item = u32> + '_ {
        let mut at = self.columns.get(&c).copied().unwrap_or(NONE);
        std::iter::from_fn(move || {
            let here = at;
            if here == NONE {
                return None;
            }
            at = self.nodes[here as usize].next;
            Some(here)
        })
    }

    fn first(&self, c: Column) -> Option<u32> {
        self.columns.get(&c).copied()
    }

    /// The node whose span holds layer `y`.
    pub(crate) fn find(&self, c: Column, y: i32) -> Option<u32> {
        self.spans(c).find(|&n| {
            let s = &self.nodes[n as usize].span;
            s.lo <= y && y < s.hi
        })
    }

    fn insert(&mut self, mut node: Node) -> u32 {
        let slot = self.free_nodes.pop().unwrap_or(self.nodes.len() as u32);
        let head = self.columns.entry(node.col).or_insert(NONE);
        node.next = *head;
        *head = slot;
        if slot as usize == self.nodes.len() {
            self.nodes.push(node);
        } else {
            self.nodes[slot as usize] = node;
        }
        slot
    }

    /// A dry node.
    pub(crate) fn dry(&mut self, c: Column, span: Span) {
        self.insert(Node::new(c, span));
    }

    /// Put a stored node back (its openings are read again).
    pub(crate) fn restore(&mut self, node: Node) -> u32 {
        let awake = node.state == State::Awake;
        let n = self.insert(node);
        if awake {
            self.list(n);
        }
        n
    }

    /// Node `n` woke or was laid to rest.
    pub(crate) fn stir(&mut self, n: u32) {
        if !std::mem::replace(&mut self.nodes[n as usize].stirred, true) {
            self.woken.push(n);
        }
    }

    /// The nodes that did since this was last asked.
    pub(crate) fn stirred(&mut self) -> Vec<u32> {
        let mut out = std::mem::take(&mut self.woken);
        out.retain(|&n| std::mem::take(&mut self.nodes[n as usize].stirred));
        out
    }

    /// Node `n` is stepped from now on.
    fn list(&mut self, n: u32) {
        if !std::mem::replace(&mut self.nodes[n as usize].listed, true) {
            self.awake.push(n);
        }
        self.stale = true;
    }

    fn cut(&mut self, e: u32) {
        let (a, b) = (self.edges[e as usize].a, self.edges[e as usize].b);
        for n in [a, b] {
            self.nodes[n as usize].links.retain(|&l| l != e);
        }
        self.edges[e as usize].a = NONE;
        self.free_edges.push(e);
        self.stale = true;
    }

    pub(crate) fn remove(&mut self, n: u32) {
        while let Some(&e) = self.nodes[n as usize].links.last() {
            self.cut(e);
        }
        let (col, next) = (self.nodes[n as usize].col, self.nodes[n as usize].next);
        let head = self.columns[&col];
        if head == n {
            if next == NONE {
                self.columns.remove(&col);
            } else {
                self.columns.insert(col, next);
            }
        } else {
            let mut at = head;
            while self.nodes[at as usize].next != n {
                at = self.nodes[at as usize].next;
            }
            self.nodes[at as usize].next = next;
        }
        if self.nodes[n as usize].listed {
            self.awake.retain(|&k| k != n);
        }
        self.nodes[n as usize].next = DEAD;
        self.nodes[n as usize].state = State::Still;
        self.free_nodes.push(n);
        self.stale = true;
    }

    /// The node at layer `y` of a column, made if there is none yet: with
    /// the water the land has there, at its rim, or dry.
    pub(crate) fn node_at(&mut self, ground: &mut Ground, c: Column, y: i32) -> Option<u32> {
        if let Some(n) = self.find(c, y) {
            return Some(n);
        }
        let span = ground.span(c, y)?;
        let mut node = Node::new(c, span);
        if let Some((level, units)) = natural_water(ground, &node) {
            node.base = level as f32;
            node.spare = node.units_to(node.base) - units;
            node.made = units;
            node.vol = units;
            node.shown = level;
            node.state = State::Rim;
        } else {
            self.recall(&mut node);
        }
        node.settle();
        node.lain = node.level;
        if node.state == State::Rim {
            node.base = node.level;
        }
        Some(self.insert(node))
    }

    /// Is the land of this new node as it was made (again), as high up as its
    /// water stood? Then so is what that comes back to.
    fn recall(&mut self, node: &mut Node) {
        let s = &node.span;
        let same = |o: &Once| (o.area, o.floor) == (s.area, s.floor) && s.hi as f32 >= o.base;
        if self.once.get(&node.key()).is_some_and(same) {
            let o = self.once.remove(&node.key()).unwrap();
            (node.base, node.made, node.spare) = (o.base, o.made, o.spare);
        }
    }

    /// Step this node from now on. Returns the units natural water brings.
    pub(crate) fn wake(&mut self, n: u32) -> i64 {
        let node = &mut self.nodes[n as usize];
        node.calm = 0;
        let was = node.state;
        if was == State::Awake {
            return 0;
        }
        node.state = State::Awake;
        node.fresh = was == State::Rim;
        node.settle();
        self.stir(n);
        self.list(n);
        if was == State::Rim {
            i64::from(self.nodes[n as usize].made)
        } else {
            0
        }
    }

    /// Look for the openings of node `n` up to a little over its surface,
    /// and the nodes behind them.
    pub(crate) fn open(&mut self, ground: &mut Ground, river: Option<&River>, n: u32) {
        let node = &self.nodes[n as usize];
        let (col, span) = (node.col, node.span);
        let reach = (node.level.ceil() as i32).max(span.lo) + AHEAD;
        if (reach - AHEAD / 2).min(span.hi) <= node.known {
            return;
        }
        if node.known == i32::MIN {
            self.feed(river, n);
        }
        let mut gaps = std::mem::take(&mut self.gaps);
        for side in SIDES {
            let far = beside(col, side);
            let low = if side.1 > 0 { col } else { far };
            ground.gaps(low, side.0, span.lo, span.hi, reach, &mut gaps);
            for &(sill, top) in &gaps {
                // one opening may lead to several floors, one over the other
                let mut y = sill;
                while y < top.min(reach) {
                    let Some(m) = self.node_at(ground, far, y) else {
                        y += 1;
                        continue;
                    };
                    let (lo, hi) = (self.nodes[m as usize].span.lo, self.nodes[m as usize].span.hi);
                    let mut part = Gap { sill: y, top: top.min(hi).min(span.hi), width: ground.width(low, side.0, y) };
                    // up out of a hole or down one: no more than gets through
                    // it, from all four sides together
                    let hole = [(col, span.lo), (far, lo)].into_iter().filter(|&(_, foot)| y - foot > super::flow::LIP as i32);
                    let hole = hole.map(|(c, foot)| ground.throat(c, foot + 1, y)).min().unwrap_or(64);
                    if hole < 40 {
                        part.width = part.width.min(hole as f32 / 8.0);
                        part.top = part.top.min(y + 2);
                    }
                    self.connect(n, m, side, part, river);
                    y = hi;
                }
            }
        }
        self.gaps = gaps;
        self.nodes[n as usize].known = reach.min(span.hi);
    }

    /// Find the natural falls that come down on node `n`.
    pub(crate) fn feed(&mut self, river: Option<&River>, n: u32) {
        let node = &mut self.nodes[n as usize];
        if let Some(river) = river.filter(|_| node.natural()) {
            let c = node.col;
            node.feeds = river.veils(c).into_iter().filter(|v| v.off == v.reach).map(|v| (v.ledge(c), v)).collect();
        }
    }

    fn connect(&mut self, n: u32, m: u32, (axis, side): (usize, i32), gap: Gap, river: Option<&River>) {
        let (a, b) = if side > 0 { (n, m) } else { (m, n) };
        for &e in &self.nodes[n as usize].links {
            let e = &mut self.edges[e as usize];
            if e.a == a && e.b == b && e.axis == axis && e.gap.sill == gap.sill {
                // (seen from the side with the lower water it may have no top)
                e.gap = Gap { top: gap.top.min(e.gap.top), ..gap };
                return;
            }
        }
        let mut edge = Edge {
            a,
            b,
            axis,
            gap,
            u: 0.0,
            q: 0,
            was: 0.0,
            felt: f32::NAN,
            u0: 0.0,
            q0: 0,
            push: 0.0,
            weir: 1.0,
            held: 0.0,
            falls: false,
            hole: f32::NAN,
            grip: 0.0,
            haul: 0.0,
        };
        let (na, nb) = (&self.nodes[a as usize], &self.nodes[b as usize]);
        edge.falls = na.level.min(nb.level) < gap.sill as f32 - super::flow::LIP;
        let upper = if na.level > nb.level { na } else { nb };
        if river.is_some() && (na.natural() && nb.natural() || edge.falls && upper.natural()) {
            edge.push = f32::NAN;
        }
        if let Some(q0) = river.filter(|_| na.natural() || nb.natural()).and_then(|r| r.flux(na.col, axis)).filter(|&q| q != 0) {
            let up = if q0 > 0 { na } else { nb };
            // (of several openings it is the one at the surface)
            if up.natural() && up.base > gap.sill as f32 && gap.top as f32 >= up.base {
                let depth = up.base.min(gap.top as f32) - gap.sill as f32;
                edge.q0 = q0;
                edge.u0 = q0 as f32 / super::flow::carried(1.0, depth, gap.width);
                if up.level > gap.sill as f32 {
                    (edge.q, edge.u) = (edge.q0, edge.u0);
                }
            }
        }
        if let Some(&u) = self.past.get(&(axis, self.nodes[a as usize].col, gap.sill)) {
            edge.u = u;
        }
        self.join(edge);
    }

    /// Put an edge into the slab.
    pub(crate) fn join(&mut self, edge: Edge) {
        let (a, b) = (edge.a, edge.b);
        if edge.q0 != 0 {
            for n in [a, b] {
                let n = &mut self.nodes[n as usize];
                n.runs = n.natural();
            }
        }
        let slot = self.free_edges.pop().unwrap_or(self.edges.len() as u32);
        if slot as usize == self.edges.len() {
            self.edges.push(edge);
        } else {
            self.edges[slot as usize] = edge;
        }
        for k in [a, b] {
            // in an order that no slab number enters: speeds are summed in it
            let mut links = std::mem::take(&mut self.nodes[k as usize].links);
            links.push(slot);
            links.sort_unstable_by_key(|&l| self.edge_key(l));
            self.nodes[k as usize].links = links;
        }
        self.stale = true;
    }

    /// The land changed: the holes in it have to be looked at again.
    pub(crate) fn holes_changed(&mut self) {
        self.edges.iter_mut().for_each(|e| e.hole = f32::NAN);
    }

    /// Take the levels from the volumes, between two steps.
    pub(crate) fn level(&mut self) {
        self.awake.iter().for_each(|&n| self.nodes[n as usize].settle());
        self.level_rest();
    }

    /// The same for water at rest beside water that is stepped.
    pub(crate) fn level_rest(&mut self) {
        for &e in &self.live {
            for n in [self.edges[e as usize].a, self.edges[e as usize].b] {
                if self.nodes[n as usize].state != State::Awake {
                    self.nodes[n as usize].settle();
                }
            }
        }
    }

    /// The edges to step.
    pub(crate) fn refresh(&mut self) {
        if !std::mem::take(&mut self.stale) {
            return;
        }
        let nodes = &mut self.nodes;
        self.awake.retain(|&n| {
            let n = &mut nodes[n as usize];
            n.listed = n.state == State::Awake;
            n.listed
        });
        let nodes = &self.nodes;
        self.live.clear();
        for &n in &self.awake {
            for &e in &nodes[n as usize].links {
                let edge = &self.edges[e as usize];
                if edge.a == n || nodes[edge.a as usize].state != State::Awake {
                    self.live.push(e);
                }
            }
        }
    }

    /// Node `n` is no longer stepped. As the rim (`made`) it is what it was
    /// when the land was made, and a river has what it differs by. Returns
    /// the units natural water brings.
    pub(crate) fn rest(&mut self, n: u32, made: bool) -> i64 {
        let node = &mut self.nodes[n as usize];
        let had = node.counted();
        node.state = if made { State::Rim } else { State::Still };
        if made && node.runs {
            (node.vol, node.level) = (node.made, node.base);
        }
        (node.lain, node.fresh) = (node.level, false);
        self.stir(n);
        self.stale = true;
        self.nodes[n as usize].counted() - had
    }

    /// The same around all that woke or lay down since [`Self::stirred`].
    pub(crate) fn unsteady_stirred(&mut self) {
        for i in 0..self.woken.len() {
            self.unsteady(self.woken[i]);
        }
    }

    /// Around node `n`, find again what keeps the current up.
    pub(crate) fn unsteady(&mut self, n: u32) {
        for i in 0..self.nodes[n as usize].links.len() {
            let m = self.edges[self.nodes[n as usize].links[i] as usize].other(n);
            for k in 0..self.nodes[m as usize].links.len() {
                let e = &mut self.edges[self.nodes[m as usize].links[k] as usize];
                // (what holds up a ledge's current does not change)
                if !e.falls && self.nodes[e.a as usize].natural() && self.nodes[e.b as usize].natural() {
                    e.push = f32::NAN;
                }
            }
        }
    }

    /// Forget the spans of the columns `at`, after the land there changed.
    /// Their neighbours look for their openings again. Until
    /// [`Self::settled`] a new edge takes up the speed of the one before.
    pub(crate) fn forget(&mut self, at: &[Column]) -> Vec<u32> {
        let mut around = vec![];
        for &c in at {
            while let Some(n) = self.first(c) {
                for k in 0..self.nodes[n as usize].links.len() {
                    let edge = &self.edges[self.nodes[n as usize].links[k] as usize];
                    self.past.insert((edge.axis, self.nodes[edge.a as usize].col, edge.gap.sill), edge.u);
                    around.push(edge.other(n));
                }
                let node = &self.nodes[n as usize];
                if node.natural() {
                    let Span { area, floor, .. } = node.span;
                    self.once.insert(node.key(), Once { area, floor, base: node.base, made: node.made, spare: node.spare });
                }
                self.remove(n);
            }
        }
        around.retain(|&m| self.nodes[m as usize].next != DEAD);
        around.sort_unstable();
        around.dedup();
        for &m in &around {
            self.nodes[m as usize].known = i32::MIN;
        }
        around
    }

    pub(crate) fn settled(&mut self) {
        self.past.clear();
    }

    /// Put `units` of water into column `c`, on the first ground at or over
    /// layer `y` (where it stood before the land changed). Returns the nodes
    /// it went to and what found no room.
    /// (`bare`: the column's own water is among the units.)
    pub(crate) fn fill(&mut self, ground: &mut Ground, c: Column, y: i32, units: i64, bare: bool, at: &mut Vec<u32>) -> i64 {
        let (mut left, mut from) = (units, y);
        while left > 0 {
            let open = (from..from + 4 * BRICK).find(|&k| self.find(c, k).is_some() || ground.span(c, k).is_some());
            let Some(open) = open else { break };
            let n = if bare { self.find(c, open) } else { self.node_at(ground, c, open) };
            let n = n.unwrap_or_else(|| {
                let span = ground.span(c, open).unwrap();
                let mut node = Node::new(c, span);
                node.shown = natural_water(ground, &node).map_or(span.lo, |w| w.0);
                self.recall(&mut node);
                self.insert(node)
            });
            let node = &mut self.nodes[n as usize];
            let room = if node.span.hi >= SKY { i32::MAX / 2 } else { node.units_to(node.span.hi as f32) };
            let put = left.min(i64::from((room - node.vol).max(0)));
            node.vol += put as i32;
            node.settle();
            left -= put;
            at.push(n);
            if node.span.hi >= SKY {
                break;
            }
            from = node.span.hi;
        }
        left
    }
}

/// The layer over the natural water in a node's span, and how much it is.
fn natural_water(ground: &mut Ground, node: &Node) -> Option<(i32, i32)> {
    let o = IVec3::new(node.col.0, 0, node.col.1);
    let mut found = None;
    let mut units = 0;
    let mut by = node.span.lo.div_euclid(BRICK);
    while by * BRICK < node.span.hi {
        let at = o.with_y(by);
        if ground.world().brick(at).is_none() {
            return found;
        }
        let own = (at, ground.free(at));
        let parts: Vec<_> = std::iter::once(own).chain(ground.strips(at)).collect();
        let parts: Vec<_> = parts.into_iter().map(|(b, free)| (ground.wet(b), free)).collect();
        for y in (by * BRICK).max(node.span.lo)..(by * BRICK + BRICK).min(node.span.hi) {
            let cells: u32 = parts.iter().map(|(wet, free)| layer_cells(wet, free, y - by * BRICK)).sum();
            if cells > 0 {
                units += cells as i32 * PART;
                found = Some((y + 1, units));
            } else if found.is_some() || y > node.span.lo + BRICK {
                return found;
            }
        }
        by += 1;
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::STONE;
    use crate::rng::Rng;
    use crate::world::World;

    /// An opening is the same whichever of its sides was looked at first,
    /// on ground as rough as it gets.
    #[test]
    fn openings_do_not_depend_on_the_order_they_are_found_in() {
        let mut rng = Rng::new(5);
        for round in 0..12 {
            let mut w = World::with_chunks(IVec3::ONE);
            w.fill_box(IVec3::ZERO, IVec3::new(32, 3, 32), STONE);
            for _ in 0..60 {
                let lo = IVec3::new(rng.range_i32(0, 30), rng.range_i32(0, 26), rng.range_i32(0, 30));
                let size = IVec3::new(rng.range_i32(1, 9), rng.range_i32(1, 9), rng.range_i32(1, 9));
                w.fill_box(lo, (lo + size).min(IVec3::splat(32)), STONE);
            }
            let look = |flip: bool| {
                let (mut net, mut ground) = (Net::default(), Ground::new(&w));
                let mut at: Vec<Column> = (0..16).map(|i| (i / 4, i % 4)).collect();
                if flip {
                    at.reverse();
                }
                for c in at {
                    let mut y = 0;
                    while y < 32 {
                        let Some(n) = net.node_at(&mut ground, c, y) else {
                            y += 1;
                            continue;
                        };
                        // (water that stands higher in some than in others)
                        let node = &mut net.nodes[n as usize];
                        y = node.span.hi;
                        node.level = node.span.lo as f32 + ((c.0 * 7 + c.1 * 3) % 5 * 4) as f32;
                        net.open(&mut ground, None, n);
                    }
                }
                net.sorted_edges().iter().map(|&e| (net.edge_key(e), net.edges[e as usize].gap)).collect::<Vec<_>>()
            };
            let (one, other) = (look(false), look(true));
            assert!(one.len() > 20, "{} openings", one.len());
            assert_eq!(one, other, "round {round}");
        }
    }
}
