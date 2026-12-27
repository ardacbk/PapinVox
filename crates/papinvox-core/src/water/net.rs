//! The water as a net: a node for each upright span of a 10 cm column that
//! water stands in or may run into, an edge for each opening between two.
//!
//! Nodes sit in a slab and are looked up by column. No result depends on
//! their numbers or on the order they are visited in: whatever several
//! edges add to a node is a whole number.
//!
//! The step works on the records where they are, so each holds what that
//! needs in as few cache lines as it goes, and the net keeps count of what
//! there is to step ([`Busy`]) as nodes wake and lie down.

use super::drain::Drain;
use super::fall::Lip;
use super::ground::{beside, Column, Gap, Ground, Span, LARGEST, SIDES, SKY};
use super::slab::{find, Busy, Over};
use super::{River, Veil, PART};
use crate::crew::survey;
use crate::fasthash::FastMap;
use crate::world::{World, BRICK};
use glam::IVec3;
use rayon::prelude::*;
use smallvec::SmallVec;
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
    /// Natural water that has come to run steadily round what is in its way:
    /// it goes on like that until something changes ([`Course`]).
    Steady,
}

/// How the water runs through an edge while one of its ends or both rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Course {
    /// Its speed, m/s, and how much higher than `b` the water stands in `a`,
    /// cells (NaN: as high, there where that has always lain and here not).
    pub u: f32,
    pub head: f32,
    /// While it is stepped: its speed since it last changed to speak of.
    pub since: f32,
}

impl Course {
    /// As the land was made.
    pub(crate) fn made(e: &Edge, more: &More, a: &Node, b: &Node) -> Self {
        Self { u: more.u0, head: a.base - b.base, since: e.u }
    }
}

/// The room bodies take up in a column: from `foot` to `head`, cells, the
/// share `shut` of it. Water in the rest of it stands the higher, so its
/// level needs no knowledge of how deep they are in.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(crate) struct Stay {
    pub foot: f32,
    pub head: f32,
    pub shut: f32,
}

impl Stay {
    pub(crate) const NONE: Self = Self { foot: 0.0, head: 0.0, shut: 0.0 };
}

/// What sets how high the water in a node stands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Basin {
    pub span: Span,
    /// The bodies in it.
    pub stay: Stay,
    /// Units it was made with: as many as there were cells of water. The
    /// span knows only its foot, so by that it would have been `spare` more.
    pub made: i32,
    pub spare: i32,
}

impl Basin {
    /// Units in one layer.
    #[inline]
    fn layer(&self) -> i32 {
        self.span.area * PART
    }

    /// The surface that `v` units stand up to. Water pressed into a full
    /// span stands in a narrow pipe over it: that is its pressure. The pipe
    /// is as wide as keeps a pressure wave no faster than a step can carry.
    #[inline]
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

    /// Units that would stand as high as `v` do, had the span no more in it
    /// than its foot shows.
    #[inline]
    fn by_span(&self, v: i32) -> f32 {
        if v >= self.made {
            (v + self.spare) as f32
        } else {
            v as f32 * ((self.made + self.spare) as f32 / self.made as f32)
        }
    }
}

/// An edge as one of its nodes knows it: its number, and which end of it
/// that node is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Link(u32);

impl Link {
    fn new(edge: u32, end: usize) -> Self {
        Self(edge << 1 | end as u32)
    }

    #[inline]
    pub(crate) fn edge(self) -> usize {
        (self.0 >> 1) as usize
    }

    /// 0: the node is `a`, 1: it is `b`.
    #[inline]
    pub(crate) fn end(self) -> usize {
        (self.0 & 1) as usize
    }
}

/// What a step goes over again and again is in the first half: the less of
/// it there is, the sooner a flood is done. What its water stands in, and
/// what is asked now and then, is in the other.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Node {
    /// Edges at this node.
    pub links: SmallVec<[Link; 5]>,
    /// Water in it, units.
    pub vol: i32,
    /// Its surface, cells ([`Node::settle`]).
    pub level: f32,
    /// Its surface in the land as made with water in it; NaN for any other.
    pub base: f32,
    /// The share of the room in it that bodies take up ([`Stay::shut`]).
    pub shut: f32,
    /// Its openings are known up to this layer (`i32::MIN`: not looked).
    pub known: i32,
    /// The layer over the highest one shown as water (the span's foot: none).
    pub shown: i32,
    pub state: State,
    /// A river runs through it. At rest it takes and gives any amount.
    pub runs: bool,
    /// Its level did not change in the last step.
    pub still: bool,
    /// Edges that lead to an awake node.
    near: u8,
    /// Steps it has been at rest, and steps a river has run steadily in it.
    pub calm: u8,
    pub steady: u8,
    /// Woken from the rim, and its falls have yet to be taken over.
    pub fresh: bool,
    /// Woken or laid to rest since the last step: it is in [`Net::woken`].
    pub stirred: bool,

    pub col: Column,
    pub span: Span,
    /// See [`Basin`].
    pub made: i32,
    pub spare: i32,
    /// From where to where bodies take up room in it ([`Stay`]).
    foot: f32,
    head: f32,
    /// The level it was laid to rest at, or that a river has had since it
    /// last changed to speak of.
    pub lain: f32,
    /// The next span in the same column.
    next: u32,
    /// The natural falls that come down on it, each with its ledge.
    pub feeds: Box<[(Column, Veil)]>,
}

const _: () = assert!(std::mem::size_of::<Node>() == 128 && std::mem::offset_of!(Node, col) == 64);

impl Node {
    pub(crate) fn new(col: Column, span: Span) -> Self {
        Self {
            col,
            span,
            vol: 0,
            shut: 0.0,
            foot: 0.0,
            head: 0.0,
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
            still: false,
            near: 0,
            calm: 0,
            steady: 0,
            links: SmallVec::new(),
            feeds: Box::default(),
            next: NONE,
        }
    }

    /// Units in one layer.
    pub(crate) fn layer(&self) -> i32 {
        self.span.area * PART
    }

    pub(crate) fn basin(&self) -> Basin {
        Basin { span: self.span, stay: self.stay(), made: self.made, spare: self.spare }
    }

    /// The bodies in it.
    #[inline]
    pub(crate) fn stay(&self) -> Stay {
        Stay { foot: self.foot, head: self.head, shut: self.shut }
    }

    pub(crate) fn crowd(&mut self, stay: Stay) {
        (self.foot, self.head, self.shut) = (stay.foot, stay.head, stay.shut);
    }

    /// Units that stand up to `level` in it.
    pub(crate) fn units_to(&self, level: f32) -> i32 {
        let (s, span) = (self.stay(), &self.span);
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

    pub(crate) fn settle(&mut self) {
        self.level = self.basin().surface(self.vol);
    }

    /// What of its water is in the ledger.
    pub(crate) fn counted(&self) -> i64 {
        i64::from(self.vol) - if self.state == State::Rim { i64::from(self.made) } else { 0 }
    }

    #[inline]
    pub(crate) fn natural(&self) -> bool {
        !self.base.is_nan()
    }

    #[inline]
    pub(crate) fn awake(&self) -> bool {
        self.state == State::Awake
    }

    /// It is stepped, or water that is runs beside it.
    #[inline]
    pub(crate) fn busy(&self) -> bool {
        self.awake() || self.near > 0
    }

    /// A river where nothing stirs it: it goes on as it is.
    #[inline]
    pub(crate) fn endless(&self) -> bool {
        self.state == State::Steady || self.state == State::Rim && self.runs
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

/// An opening between two nodes; `a` lies on its low side along its axis.
#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub(crate) struct Edge {
    pub a: u32,
    pub b: u32,
    pub gap: Gap,
    /// Speed of the water through it from `a` to `b`, m/s, and what goes
    /// through in a tick at the pace of the last step, units.
    pub u: f32,
    pub q: i32,
    pub along: u8,
    /// The water behind it is so low that it falls.
    pub falls: bool,
    /// How many of its ends are awake.
    awake: u8,
    /// There is [`More`] to it than that.
    pub more: bool,
}

const _: () = assert!(std::mem::size_of::<Edge>() == 32);

/// What there is to some edges besides: those of a river, over a hole and in
/// the hold of bodies. (Most of a flood has none of it.)
#[derive(Clone, Copy, Debug)]
pub(crate) struct More {
    /// The speed and the units in the land as made (a river's current).
    pub u0: f32,
    pub q0: i32,
    /// How well a ledge of a river lets it over, against any other lip (NaN:
    /// to be found), and the head that it holds back, m^1.5.
    pub weir: f32,
    pub held: f32,
    /// How much of it gets through the hole it falls down ([`Ground::hole`]).
    /// NaN: not looked, or it is too shallow to matter.
    pub hole: f32,
    /// Hold of bodies on the water in it, as a share a step, and the speed
    /// along it, m/s, that they hold it at.
    pub grip: f32,
    pub haul: f32,
}

impl More {
    pub(crate) const NONE: Self = Self { u0: 0.0, q0: 0, weir: 1.0, held: 0.0, hole: f32::NAN, grip: 0.0, haul: 0.0 };

    fn is_none(&self) -> bool {
        self.u0 == 0.0 && self.q0 == 0 && self.weir == 1.0 && self.held == 0.0 && self.hole.is_nan() && self.grip == 0.0
    }
}

impl Edge {
    /// An opening as the ground has it, with no water in it.
    pub(crate) fn new(a: u32, b: u32, axis: usize, gap: Gap) -> Self {
        Self { a, b, gap, u: 0.0, q: 0, along: axis as u8, falls: false, awake: 0, more: false }
    }

    #[inline]
    pub(crate) fn axis(&self) -> usize {
        usize::from(self.along)
    }

    /// Water is stepped at one of its ends.
    #[inline]
    pub(crate) fn live(&self) -> bool {
        self.awake > 0
    }

    /// Water is stepped at one of its ends, and not at the other.
    #[inline]
    pub(crate) fn at_rim(&self) -> bool {
        self.awake == 1
    }

    pub(crate) fn other(&self, n: u32) -> u32 {
        if self.a == n {
            self.b
        } else {
            self.a
        }
    }
}

/// Layers over water without room up to which ground for it is looked for.
pub(crate) const ABOVE: i32 = 4 * BRICK;

/// Columns along the side of the squares that nodes are counted in.
const AROUND: i32 = 16;

fn square(c: Column) -> Column {
    (c.0.div_euclid(AROUND), c.1.div_euclid(AROUND))
}

/// An opening of a node on one side, the span it leads to and, if there is no
/// node yet, the natural water in that.
struct Door {
    side: (usize, i32),
    gap: Gap,
    far: Span,
    water: Option<(i32, i32)>,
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
    /// By edge. (It is changed by [`Net::change`] and nothing else.)
    pub mores: Vec<More>,
    pub courses: Vec<Course>,
    free_nodes: Vec<u32>,
    free_edges: Vec<u32>,
    columns: FastMap<Column, u32>,
    /// How many nodes there are in each square of [`AROUND`] columns.
    around: FastMap<Column, u32>,
    /// Edges with an awake node, and all the nodes they join.
    pub live: Busy,
    pub busy: Busy,
    /// Nodes that are stepped.
    awake: usize,
    /// What each edge brings its ends in this step, units (none of one that
    /// is not live).
    pub gives: Vec<[i32; 2]>,
    /// Nodes that were woken or laid to rest since the last step (and
    /// slots that are no longer theirs: [`Node::stirred`] tells).
    woken: Vec<u32>,
    /// The natural water of spans whose land has changed since, by their
    /// key: the area and the floor they had, and its surface. When the land
    /// is as it was again, so is the water ([`Net::recall`]).
    pub once: BTreeMap<(i32, i32, i32), Once>,
    /// Speed of the edges that were there before the land around them was
    /// read again, by axis, column on the low side and sill.
    past: FastMap<(usize, Column, i32), f32>,
    /// The holes that stand under water. Both halves of their columns are
    /// nodes for as long as they do.
    pub drains: Vec<Drain>,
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
        let mut out: Vec<u32> = self.all().flat_map(|(_, n)| n.links.iter().filter(|l| l.end() == 0).map(|l| l.edge() as u32)).collect();
        out.sort_unstable_by_key(|&e| self.edge_key(e));
        out
    }

    /// What tells an edge from every other, whatever its number: the keys of
    /// its nodes round its axis, and its sill.
    pub(crate) fn edge_key(&self, e: u32) -> impl Ord + std::fmt::Debug + use<> {
        let e = &self.edges[e as usize];
        (self.nodes[e.a as usize].key(), e.along, self.nodes[e.b as usize].key(), e.gap.sill)
    }

    /// The lip that edge `e` pours over, on from its low side (`up`) or back.
    pub(crate) fn lip(&self, e: u32, up: bool) -> Lip {
        let e = &self.edges[e as usize];
        let c = self.nodes[e.a as usize].col;
        (c.0, c.1, e.along, e.gap.sill, if up { 1 } else { -1 })
    }

    /// The edges at node `n`.
    pub(crate) fn ways(&self, n: u32) -> impl Iterator<Item = &Edge> + Clone {
        self.nodes[n as usize].links.iter().map(|l| &self.edges[l.edge()])
    }

    /// The nodes behind them.
    /// The same, each with what there is more to it.
    pub(crate) fn ways_on(&self, n: u32) -> impl Iterator<Item = (&Edge, &More)> + Clone {
        self.nodes[n as usize].links.iter().map(|l| (&self.edges[l.edge()], &self.mores[l.edge()]))
    }

    /// What there is more to edge `e`.
    pub(crate) fn more(&self, e: u32) -> &More {
        &self.mores[e as usize]
    }

    pub(crate) fn change(&mut self, e: u32, how: impl FnOnce(&mut More)) {
        let more = &mut self.mores[e as usize];
        how(more);
        self.edges[e as usize].more = !more.is_none();
    }

    pub(crate) fn beside(&self, n: u32) -> impl Iterator<Item = u32> + '_ {
        self.ways(n).map(move |e| e.other(n))
    }

    /// Nodes that are stepped: how many, and which `look` finds something
    /// of, in slab order.
    pub(crate) fn stepped(&self) -> usize {
        self.awake
    }

    pub(crate) fn awake<F: Send>(&self, look: impl Fn(u32, &Node) -> Option<F> + Sync + Send) -> Vec<F> {
        let found =
            find(Over::Busy(&self.busy), &self.nodes, |i, n, out: &mut Vec<F>| out.extend(Some(n).filter(|n| n.awake()).and_then(|n| look(i as u32, n))));
        found.into_iter().flatten().collect()
    }

    /// The first `most` in their order of what `look` finds of nodes that are
    /// stepped.
    pub(crate) fn first_awake<F: Ord + Send>(&self, most: usize, look: impl Fn(u32, &Node) -> Option<F> + Sync + Send) -> Vec<F> {
        let first = |mut of: Vec<F>| {
            if of.len() > most {
                of.select_nth_unstable(most);
                of.truncate(most);
            }
            of
        };
        let found =
            find(Over::Busy(&self.busy), &self.nodes, |i, n, out: &mut Vec<F>| out.extend(Some(n).filter(|n| n.awake()).and_then(|n| look(i as u32, n))));
        // (many at a time are sorted out where they were found)
        let found = found.into_par_iter().fold(Vec::new, |mut a, b| {
            a.extend(b);
            if a.len() > 8 * most {
                first(a)
            } else {
                a
            }
        });
        let out = found.reduce(Vec::new, |mut a, b| {
            a.extend(b);
            first(a)
        });
        let mut out = first(out);
        out.sort_unstable();
        out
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

    /// Is there no node in the columns from `a` to `b`? (It may say there is
    /// one if it is only close by.)
    pub(crate) fn none_in(&self, a: Column, b: Column) -> bool {
        let (a, b) = (square(a), square(b));
        !(a.0..=b.0).any(|x| (a.1..=b.1).any(|z| self.around.contains_key(&(x, z))))
    }

    /// The node whose span holds layer `y`.
    pub(crate) fn find(&self, c: Column, y: i32) -> Option<u32> {
        self.spans(c).find(|&n| {
            let s = &self.nodes[n as usize].span;
            s.lo <= y && y < s.hi
        })
    }

    pub(super) fn insert(&mut self, mut node: Node) -> u32 {
        let slot = self.free_nodes.pop().unwrap_or(self.nodes.len() as u32);
        let head = self.columns.entry(node.col).or_insert(NONE);
        node.next = *head;
        *head = slot;
        *self.around.entry(square(node.col)).or_insert(0) += 1;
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
    pub(crate) fn restore(&mut self, mut node: Node) -> u32 {
        let state = std::mem::replace(&mut node.state, State::Still);
        let n = self.insert(node);
        self.turn(n, state);
        n
    }

    /// Node `n` is in this state from now on: keep count of what there is
    /// to step.
    fn turn(&mut self, n: u32, state: State) {
        let node = &mut self.nodes[n as usize];
        let was = std::mem::replace(&mut node.state, state) == State::Awake;
        let now = state == State::Awake;
        if was == now {
            return;
        }
        self.awake = if now { self.awake + 1 } else { self.awake - 1 };
        if node.near == 0 {
            self.count(n, now);
        }
        for i in 0..self.nodes[n as usize].links.len() {
            let e = self.nodes[n as usize].links[i].edge();
            let far = self.edges[e].other(n);
            self.neighbour(e, now);
            self.approach(far, now);
        }
    }

    /// Node `n` has come to be busy, or no longer is.
    fn count(&mut self, n: u32, busy: bool) {
        if busy {
            self.busy.add(n);
        } else {
            self.busy.drop(n);
        }
    }

    /// An end of edge `e` woke, or lay down.
    fn neighbour(&mut self, e: usize, woke: bool) {
        let edge = &mut self.edges[e];
        if woke {
            edge.awake += 1;
            if edge.awake == 1 {
                self.live.add(e as u32);
            }
        } else {
            edge.awake -= 1;
            if edge.awake == 0 {
                self.live.drop(e as u32);
                self.gives[e] = [0; 2];
            }
        }
    }

    /// The node behind an edge of node `n` woke, or lay down.
    fn approach(&mut self, n: u32, woke: bool) {
        let node = &mut self.nodes[n as usize];
        let was = node.busy();
        node.near = if woke { node.near + 1 } else { node.near - 1 };
        let now = node.busy();
        if was != now {
            self.count(n, now);
        }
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

    pub(super) fn cut(&mut self, e: u32) {
        let Edge { a, b, .. } = self.edges[e as usize];
        for (n, far) in [(a, b), (b, a)] {
            self.nodes[n as usize].links.retain(|l| l.edge() != e as usize);
            if self.nodes[far as usize].awake() {
                self.neighbour(e as usize, false);
                self.approach(n, false);
            }
        }
        self.edges[e as usize].a = NONE;
        self.free_edges.push(e);
    }

    /// Take these nodes and their edges out.
    pub(crate) fn remove(&mut self, gone: &[u32]) {
        for &n in gone {
            self.turn(n, State::Still);
            while let Some(&l) = self.nodes[n as usize].links.last() {
                self.cut(l.edge() as u32);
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
            self.nodes[n as usize].next = DEAD;
            let here = self.around.get_mut(&square(col)).expect("a node was here");
            *here -= 1;
            if *here == 0 {
                self.around.remove(&square(col));
            }
        }
        self.free_nodes.extend_from_slice(gone);
    }

    /// The node at layer `y` of a column, made if there is none yet: with
    /// the water the land has there, at its rim, or dry.
    pub(crate) fn node_at(&mut self, ground: &mut Ground, c: Column, y: i32) -> Option<u32> {
        if let Some(n) = self.find(c, y) {
            return Some(n);
        }
        let span = ground.span(c, y)?;
        let water = ground.natural_water(c, span);
        Some(self.make(c, span, water))
    }

    /// A node for this span, with the natural water that is in it.
    pub(crate) fn make(&mut self, c: Column, span: Span, water: Option<(i32, i32)>) -> u32 {
        let mut node = Node::new(c, span);
        if let Some((level, units)) = water {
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
        self.insert(node)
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
        (node.calm, node.steady) = (0, 0);
        let was = node.state;
        if was == State::Awake {
            return 0;
        }
        node.fresh = was == State::Rim;
        node.settle();
        let brings = if was == State::Rim { i64::from(node.made) } else { 0 };
        self.stir(n);
        self.turn(n, State::Awake);
        brings
    }

    /// Up to where the openings of node `n` are to be looked for now. None:
    /// they are known.
    fn reach(&self, n: u32) -> Option<i32> {
        let node = &self.nodes[n as usize];
        // (what is known at all is so from a little over its foot on)
        if node.known >= node.level.ceil() as i32 + AHEAD / 2 {
            return None;
        }
        let reach = (node.level.ceil() as i32).max(node.span.lo) + AHEAD;
        ((reach - AHEAD / 2).min(node.span.hi) > node.known).then_some(reach)
    }

    /// Look for the openings of node `n` up to a little over its surface,
    /// and the nodes behind them.
    pub(crate) fn open(&mut self, ground: &mut Ground, river: Option<&River>, n: u32) {
        if let Some(reach) = self.reach(n) {
            let doors = self.look(ground, n, reach);
            self.build(river, n, reach, doors);
        }
    }

    /// The same for all of these, on all cores.
    pub(crate) fn open_all(&mut self, world: &World, river: Option<&River>, of: &[u32]) {
        let new: Vec<(u32, i32)> = of.iter().filter_map(|&n| Some((n, self.reach(n)?))).collect();
        let doors = survey(|| Ground::new(world), &new, |ground, &(n, reach)| self.look(ground, n, reach));
        for ((n, reach), doors) in new.into_iter().zip(doors) {
            self.build(river, n, reach, doors);
        }
    }

    /// The same for all that are stepped.
    pub(crate) fn open_awake(&mut self, world: &World, river: Option<&River>) {
        let short = self.awake(|n, _| self.reach(n).map(|_| n));
        self.open_all(world, river, &short);
    }

    /// The same for what woke since [`Self::stirred`].
    pub(crate) fn open_woken(&mut self, world: &World, river: Option<&River>) {
        let woken: Vec<u32> = self.woken.iter().copied().filter(|&n| self.nodes[n as usize].stirred && self.nodes[n as usize].awake()).collect();
        self.open_all(world, river, &woken);
    }

    /// The openings of node `n` up to layer `reach`.
    fn look(&self, ground: &mut Ground, n: u32, reach: i32) -> Vec<Door> {
        let Node { col, span, .. } = self.nodes[n as usize];
        let (mut gaps, mut doors) = (vec![], vec![]);
        for side in SIDES {
            let far = beside(col, side);
            let low = if side.1 > 0 { col } else { far };
            ground.gaps(low, side.0, span.lo, span.hi, reach, &mut gaps);
            for &(sill, top) in &gaps {
                // one opening may lead to several floors, one over the other
                let mut y = sill;
                while y < top.min(reach) {
                    let there = self.find(far, y).map(|m| self.nodes[m as usize].span);
                    let Some(behind) = there.or_else(|| ground.span(far, y)) else {
                        y += 1;
                        continue;
                    };
                    let mut gap = Gap { sill: y, top: top.min(behind.hi).min(span.hi), width: ground.width(low, side.0, y) };
                    // up out of a hole or down one: no more than gets through
                    // it, from all four sides together
                    let hole = [(col, span.lo), (far, behind.lo)].into_iter().filter(|&(_, foot)| y - foot > super::flow::LIP as i32);
                    let hole = hole.map(|(c, foot)| ground.throat(c, foot + 1, y)).min().unwrap_or(64);
                    if hole < 40 {
                        gap.width = gap.width.min(hole as f32 / 8.0);
                        gap.top = gap.top.min(y + 2);
                    }
                    let water = there.is_none().then(|| ground.natural_water(far, behind)).flatten();
                    doors.push(Door { side, gap, far: behind, water });
                    y = behind.hi;
                }
            }
        }
        doors
    }

    /// Join node `n` to what is behind its openings up to layer `reach`.
    fn build(&mut self, river: Option<&River>, n: u32, reach: i32, doors: Vec<Door>) {
        if self.nodes[n as usize].known == i32::MIN {
            self.feed(river, n);
        }
        let Node { col, span, .. } = self.nodes[n as usize];
        for d in doors {
            let far = beside(col, d.side);
            let m = self.find(far, d.gap.sill).unwrap_or_else(|| self.make(far, d.far, d.water));
            self.connect(n, m, d.side, d.gap, river);
        }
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
        for l in &self.nodes[n as usize].links {
            let e = &mut self.edges[l.edge()];
            if e.a == a && e.b == b && e.axis() == axis && e.gap.sill == gap.sill {
                // (seen from the side with the lower water it may have no top)
                e.gap = Gap { top: gap.top.min(e.gap.top), ..gap };
                return;
            }
        }
        let mut edge = Edge::new(a, b, axis, gap);
        let (na, nb) = (&self.nodes[a as usize], &self.nodes[b as usize]);
        edge.falls = na.level.min(nb.level) < gap.sill as f32 - super::flow::LIP;
        let upper = if na.level > nb.level { na } else { nb };
        let mut more = More::NONE;
        if river.is_some() && edge.falls && upper.natural() {
            more.weir = f32::NAN;
        }
        if let Some(q0) = river.filter(|_| na.natural() || nb.natural()).and_then(|r| r.flux(na.col, axis)).filter(|&q| q != 0) {
            let up = if q0 > 0 { na } else { nb };
            // (of several openings it is the one at the surface)
            if up.natural() && up.base > gap.sill as f32 && gap.top as f32 >= up.base {
                let depth = up.base.min(gap.top as f32) - gap.sill as f32;
                more.q0 = q0;
                more.u0 = q0 as f32 / super::flow::carried(1.0, depth, gap.width);
                if up.level > gap.sill as f32 {
                    (edge.q, edge.u) = (more.q0, more.u0);
                }
            }
        }
        if let Some(&u) = self.past.get(&(axis, self.nodes[a as usize].col, gap.sill)) {
            edge.u = u;
        }
        self.join(edge, more, None);
    }

    /// Put an edge into the slab.
    pub(crate) fn join(&mut self, mut edge: Edge, more: More, course: Option<Course>) {
        let (a, b) = (edge.a, edge.b);
        let course = course.unwrap_or_else(|| Course::made(&edge, &more, &self.nodes[a as usize], &self.nodes[b as usize]));
        edge.more = !more.is_none();
        if more.q0 != 0 {
            for n in [a, b] {
                let n = &mut self.nodes[n as usize];
                n.runs = n.natural();
            }
        }
        let slot = self.free_edges.pop().unwrap_or(self.edges.len() as u32);
        if slot as usize == self.edges.len() {
            self.edges.push(edge);
            self.mores.push(more);
            self.courses.push(course);
            self.gives.push([0; 2]);
        } else {
            self.edges[slot as usize] = edge;
            self.mores[slot as usize] = more;
            self.courses[slot as usize] = course;
        }
        for (end, (k, far)) in [(a, b), (b, a)].into_iter().enumerate() {
            // in an order that no slab number enters: speeds are summed in it
            let mut links = std::mem::take(&mut self.nodes[k as usize].links);
            links.push(Link::new(slot, end));
            links.sort_unstable_by_key(|l| self.edge_key(l.edge() as u32));
            self.nodes[k as usize].links = links;
            if self.nodes[far as usize].awake() {
                self.neighbour(slot as usize, true);
                self.approach(k, true);
            }
        }
    }

    /// The land changed in the bricks from `lo` to `hi`: the holes that go on
    /// as far as there have to be looked at again.
    pub(crate) fn holes_changed(&mut self, lo: IVec3, hi: IVec3) {
        let far = LARGEST as i32;
        for i in 0..self.edges.len() {
            let e = &self.edges[i];
            if !e.more || e.a == NONE || self.mores[i].hole.is_nan() {
                continue;
            }
            let c = self.nodes[e.a as usize].col;
            let near = (lo.x - far..=hi.x + far).contains(&c.0) && (lo.z - far..=hi.z + far).contains(&c.1);
            if near && (lo.y..=hi.y + 1).contains(&e.gap.sill.div_euclid(BRICK)) {
                self.change(i as u32, |more| more.hole = f32::NAN);
            }
        }
    }

    /// Node `n` is no longer stepped. As the rim it is what it was when the
    /// land was made, and a river has what it differs by. Returns the units
    /// natural water brings.
    pub(crate) fn rest(&mut self, n: u32, state: State) -> i64 {
        let had = self.nodes[n as usize].counted();
        self.turn(n, state);
        let node = &mut self.nodes[n as usize];
        if state == State::Rim && node.runs {
            (node.vol, node.level) = (node.made, node.base);
        }
        (node.lain, node.fresh) = (node.level, false);
        let brings = node.counted() - had;
        self.stir(n);
        for l in &self.nodes[n as usize].links {
            let (e, more) = (&mut self.edges[l.edge()], &self.mores[l.edge()]);
            let (a, b) = (&self.nodes[e.a as usize], &self.nodes[e.b as usize]);
            let steady = [a, b].iter().any(|n| n.state == State::Steady);
            if !steady && !e.live() {
                (e.u, e.q) = (more.u0, more.q0);
            }
            let course = &mut self.courses[l.edge()];
            *course = if steady { Course { u: e.u, head: a.level - b.level, since: e.u } } else { Course::made(e, more, a, b) };
        }
        brings
    }

    /// What comes in the place of edge `e` takes up its speed (until
    /// [`Self::settled`]).
    pub(super) fn remember(&mut self, e: u32) {
        let edge = &self.edges[e as usize];
        self.past.insert((edge.axis(), self.nodes[edge.a as usize].col, edge.gap.sill), edge.u);
    }

    /// Forget the spans of the columns `at`, after the land there changed.
    /// Their neighbours look for their openings again. Until
    /// [`Self::settled`] a new edge takes up the speed of the one before.
    pub(crate) fn forget(&mut self, at: &[Column]) -> Vec<u32> {
        let mut around = vec![];
        let gone: Vec<u32> = at.iter().flat_map(|&c| self.spans(c)).collect();
        for &n in &gone {
            for i in 0..self.nodes[n as usize].links.len() {
                let e = self.nodes[n as usize].links[i].edge();
                self.remember(e as u32);
                around.push(self.edges[e].other(n));
            }
            let node = &self.nodes[n as usize];
            if node.natural() {
                let Span { area, floor, .. } = node.span;
                self.once.insert(node.key(), Once { area, floor, base: node.base, made: node.made, spare: node.spare });
            }
        }
        self.remove(&gone);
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

    /// A node for the span at layer `y` of a column whose water is yet to be
    /// put in.
    pub(super) fn bare(&mut self, ground: &mut Ground, c: Column, y: i32) -> Option<u32> {
        let span = ground.span(c, y)?;
        let mut node = Node::new(c, span);
        node.shown = ground.natural_water(c, span).map_or(span.lo, |w| w.0);
        self.recall(&mut node);
        Some(self.insert(node))
    }

    /// Put `units` of water into column `c`, on the first ground at or over
    /// layer `y` (where it stood before the land changed). Returns the nodes
    /// it went to and what found no room.
    /// (`bare`: the column's own water is among the units.)
    pub(crate) fn fill(&mut self, ground: &mut Ground, c: Column, y: i32, units: i64, bare: bool, at: &mut Vec<u32>) -> i64 {
        let (mut left, mut from) = (units, y);
        while left > 0 {
            let open = (from..from + ABOVE).find(|&k| self.find(c, k).is_some() || ground.span(c, k).is_some());
            let Some(open) = open else { break };
            let n = if bare { self.find(c, open).or_else(|| self.bare(ground, c, open)) } else { self.node_at(ground, c, open) };
            let n = n.expect("there is a span");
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
