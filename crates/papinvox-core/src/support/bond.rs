//! What a felled trunk still hangs on.
//!
//! Where trees grow close, the part above a cut often touches a neighbour:
//! a few branches grow into each other, or one leans on a bank. Seen cell by
//! cell the part is held, and it would stay up there as if by magic. So the
//! wood above a cut that went all the way through is weighed against what it
//! touches: the bond to everything anchored is a minimum cut, in cell faces.
//! When it is weaker than the trunk that was cut, the part tears free there.
//! Stems of one clump can be grown together more than that: then the wood
//! over the cut is shared out, every piece going with the stem it is closest
//! to, and what belongs to the cut one comes down.
//!
//! The graph's nodes are lumps (see [`super::cubes`]), the edges the faces
//! two of them share, the source is the fresh cut and the sink whatever
//! stands by itself. The flow stops as soon as it shows that the bond holds.
//!
//! A clump is up to [`REACH`] lumps, gone over a few dozen times: every
//! stage can stop after any unit of work and go on in the next tick.

use super::bricks::{CellSet, Land};
use super::cubes::{corners, cube, faces, flood, shifts, Lump, Lumps};
use super::fell::{cells_of, wood};
use crate::bits::{and, less, or, Bits};
use crate::field::terrain;
use crate::world::World;
use glam::IVec3;

/// Share of the trunk's cross-section a bond needs to hold a part, in percent.
const HOLDS: usize = 80;
/// Lumps looked at at most; whatever lies beyond counts as standing.
const REACH: usize = 40_000;
/// Rounds of flow at most: what carries on after them is bound well enough.
const ROUNDS: u32 = 24;
/// Lumps met in a unit of work, and lumps gone over again.
const MET: usize = 6;
const PASSED: usize = 60;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Edge {
    to: u32,
    back: u32,
    cap: i32,
}

/// The lumps' bonds.
#[derive(Default)]
struct Graph {
    /// Edges per lump, in order: `edges[first[i]..first[i + 1]]`.
    first: Vec<u32>,
    edges: Vec<Edge>,
    source: Vec<i32>,
    sink: Vec<i32>,
}

impl Graph {
    fn len(&self) -> usize {
        self.source.len()
    }

    fn out(&self, i: usize) -> std::ops::Range<usize> {
        self.first[i] as usize..self.first[i + 1] as usize
    }

    /// Pair the edges of lump `i` with those the other way. Both were counted
    /// over the same faces, but for lumps met beyond reach from one side.
    fn pair(&mut self, i: usize) {
        for e in self.out(i) {
            if self.edges[e].back != NONE {
                continue;
            }
            let back = self.out(self.edges[e].to as usize).find(|&b| self.edges[b].to as usize == i);
            if let Some(b) = back {
                self.edges[e].back = b as u32;
                self.edges[b].back = e as u32;
            }
        }
    }
}

/// How many steps every lump is from the source, as far as the nearest sink.
struct Levels {
    level: Vec<u32>,
    queue: Vec<u32>,
    read: usize,
    nearest: u32,
}

impl Levels {
    fn new(g: &Graph) -> Self {
        let queue: Vec<u32> = (0..g.len() as u32).filter(|&i| g.source[i as usize] > 0).collect();
        let mut level = vec![NONE; g.len()];
        queue.iter().for_each(|&i| level[i as usize] = 0);
        Self { level, queue, read: 0, nearest: NONE }
    }

    /// True when they are found.
    fn step(&mut self, g: &Graph) -> bool {
        for _ in 0..PASSED {
            let Some(&i) = self.queue.get(self.read) else { return true };
            self.read += 1;
            let i = i as usize;
            if self.level[i] >= self.nearest {
                return true;
            }
            if g.sink[i] > 0 {
                self.nearest = self.level[i];
                continue;
            }
            for e in g.out(i) {
                let Edge { to, cap, .. } = g.edges[e];
                if cap > 0 && self.level[to as usize] == NONE {
                    self.level[to as usize] = self.level[i] + 1;
                    self.queue.push(to);
                }
            }
        }
        false
    }
}

/// All the flow that goes down the levels to a sink.
struct Push {
    level: Vec<u32>,
    /// The edge each lump is at.
    at: Vec<u32>,
    source: usize,
    path: Vec<usize>,
    /// The lump the path has got to.
    tip: Option<usize>,
}

impl Push {
    fn new(g: &Graph, level: Vec<u32>) -> Self {
        Self { level, at: g.first[..g.len()].to_vec(), source: 0, path: vec![], tip: None }
    }

    /// True when no more goes, or `flow` has come to `limit`.
    fn step(&mut self, g: &mut Graph, flow: &mut i32, limit: i32) -> bool {
        for _ in 0..PASSED {
            let Some(i) = self.tip else {
                let next = (self.source..g.len()).find(|&s| g.source[s] > 0 && self.level[s] == 0);
                let Some(s) = next.filter(|_| *flow < limit) else { return true };
                self.source = s;
                self.path.clear();
                self.tip = Some(s);
                continue;
            };
            if g.sink[i] > 0 {
                let push = self.path.iter().map(|&e| g.edges[e].cap).fold(g.source[self.source].min(g.sink[i]), i32::min);
                for &e in &self.path {
                    g.edges[e].cap -= push;
                    let back = g.edges[e].back as usize;
                    g.edges[back].cap += push;
                }
                g.source[self.source] -= push;
                g.sink[i] -= push;
                *flow += push;
                self.tip = None;
                continue;
            }
            let down = (self.at[i]..g.first[i + 1]).find(|&e| {
                let e = g.edges[e as usize];
                e.cap > 0 && e.back != NONE && self.level[e.to as usize] == self.level[i] + 1
            });
            self.tip = if let Some(e) = down {
                self.at[i] = e;
                self.path.push(e as usize);
                Some(g.edges[e as usize].to as usize)
            } else {
                // a dead end: never come here again
                self.level[i] = NONE;
                self.path.pop().map(|e| g.edges[g.edges[e].back as usize].to as usize)
            };
        }
        false
    }
}

/// Everything that no longer leads to the sink falls.
struct Tear {
    loose: Vec<bool>,
    open: Vec<u32>,
}

impl Tear {
    fn new(g: &Graph) -> Self {
        let open: Vec<u32> = (0..g.len() as u32).filter(|&i| g.sink[i as usize] > 0).collect();
        Self { loose: g.sink.iter().map(|&s| s <= 0).collect(), open }
    }

    fn step(&mut self, g: &Graph) -> bool {
        for _ in 0..PASSED {
            let Some(i) = self.open.pop() else { return true };
            for e in g.out(i as usize) {
                let Edge { to, back, .. } = g.edges[e];
                if back != NONE && g.edges[back as usize].cap > 0 && std::mem::replace(&mut self.loose[to as usize], false) {
                    self.open.push(to);
                }
            }
        }
        false
    }
}

/// Every lump goes with the stem it is closest to along the wood, counted
/// from the ground: both the cut and the standing stems start at their
/// height. Ties stand.
struct Share {
    loose: Vec<bool>,
    done: Vec<bool>,
    /// By how far they are: lumps reached, and whether from the cut stem.
    queue: Vec<Vec<(u32, bool)>>,
    far: usize,
    read: usize,
}

impl Share {
    fn new(g: &Graph, stem: &[u32], height: impl Fn(u32) -> i32) -> Self {
        let mut queue: Vec<Vec<(u32, bool)>> = vec![vec![]];
        let standing = (0..g.len() as u32).filter(|&i| g.sink[i as usize] > 0).map(|i| (i, false));
        for (i, falls) in standing.chain(stem.iter().map(|&i| (i, true))) {
            let far = height(i) as usize;
            if queue.len() <= far {
                queue.resize(far + 1, vec![]);
            }
            queue[far].push((i, falls));
        }
        Self { loose: vec![false; g.len()], done: vec![false; g.len()], queue, far: 0, read: 0 }
    }

    fn step(&mut self, g: &Graph) -> bool {
        for _ in 0..PASSED {
            let Some(&(i, falls)) = self.queue[self.far].get(self.read) else {
                self.queue[self.far] = vec![];
                (self.far, self.read) = (self.far + 1, 0);
                if self.far == self.queue.len() {
                    return true;
                }
                continue;
            };
            self.read += 1;
            let i = i as usize;
            if std::mem::replace(&mut self.done[i], true) {
                continue;
            }
            self.loose[i] = falls;
            if self.queue.len() == self.far + 1 {
                self.queue.push(vec![]);
            }
            let next = g.out(i).map(|e| g.edges[e].to).filter(|&to| !self.done[to as usize]);
            self.queue[self.far + 1].extend(next.map(|to| (to, falls)));
        }
        false
    }
}

/// Lumps are of cells that carry, and end where those stand by themselves or
/// are part of the land.
fn look<'a>(world: &'a World, land: &'a mut Land) -> impl FnMut(IVec3) -> [Bits; 2] + 'a {
    |b| {
        let look = land.look(world, b);
        let holds = world.brick(b).map_or(look.stands, |brick| or(&look.stands, &brick.bits_where(&terrain)));
        [less(&look.carry, &holds), holds]
    }
}

enum Stage {
    /// Find the lumps and what they touch.
    Flood,
    Pair,
    Levels(Levels),
    Push(Push),
    Tear(Tear),
    Share(Share),
    /// The cells of the loose lumps.
    Gather(Vec<bool>),
}

/// The weighing of one side of a cut, in steps of bounded work.
pub(super) struct Bond {
    stage: Stage,
    lumps: Lumps,
    /// The next lump a stage that goes through them in order comes to.
    next: usize,
    graph: Graph,
    flow: i32,
    rounds: u32,
    limit: i32,
    /// The lumps of the cut trunk's section, when it is the part over the cut.
    stem: Vec<u32>,
    part: CellSet,
}

pub(super) enum Verdict {
    Working,
    Held,
    Loose(CellSet),
}

impl Bond {
    pub(super) fn new(world: &World, land: &mut Land, face: &[(IVec3, Bits)], over: bool) -> Self {
        let mut b = Self {
            stage: Stage::Flood,
            lumps: Lumps::default(),
            next: 0,
            graph: Graph { first: vec![0], ..Graph::default() },
            flow: 0,
            rounds: 0,
            limit: (cells_of(face).count() * HOLDS / 100).max(1) as i32,
            stem: vec![],
            part: CellSet::default(),
        };
        for &(at, cells) in face {
            // (some of it may be gone since)
            let there = world.brick(at).map_or([0; 8], |brick| and(&cells, &brick.bits_where(&wood)));
            let first = b.lumps.cubes_of(at, &mut look(world, land));
            for (place, corner) in (first..).zip(corners()) {
                let mut left = cube(&there, corner * 4);
                // what stands there itself holds at once
                let holds = b.lumps.end(place);
                b.flow += (left & holds).count_ones() as i32;
                left &= b.lumps.of(place);
                while left != 0 {
                    let i = b.lump(place, left) as usize;
                    let own = left & b.lumps.all[i].cells;
                    b.graph.source[i] += own.count_ones() as i32;
                    left &= !own;
                }
            }
        }
        if over {
            b.stem = (0..b.lumps.len() as u32).collect();
        }
        b
    }

    /// The lump that the first of these cells of a cube is in, found or new.
    fn lump(&mut self, cube: u32, cells: u64) -> u32 {
        let i = self.lumps.at(cube, cells);
        self.graph.source.resize(self.lumps.len(), 0);
        self.graph.sink.resize(self.lumps.len(), 0);
        i
    }

    /// The edges of the next lump. The faces towards what stands by itself
    /// lead to the sink.
    fn flood(&mut self, world: &World, land: &mut Land) {
        let i = self.next;
        self.next += 1;
        let Lump { cube, cells } = self.lumps.all[i];
        let holds = self.lumps.end(cube);
        let mut sink = shifts(cells).into_iter().map(|m| (m & holds).count_ones()).sum::<u32>();
        let from = self.graph.edges.len();
        for (side, touched) in faces(cells).into_iter().enumerate().filter(|f| f.1 != 0) {
            let next = self.lumps.beside(cube, side, &mut look(world, land));
            sink += (touched & self.lumps.end(next)).count_ones();
            let of = self.lumps.of(next);
            let mut left = touched & of;
            while left != 0 {
                if self.lumps.len() >= REACH && self.lumps.known(next, left).is_none() {
                    let beyond = flood(left & left.wrapping_neg(), of);
                    sink += (left & beyond).count_ones();
                    left &= !beyond;
                    continue;
                }
                let j = self.lump(next, left);
                let own = self.lumps.all[j as usize].cells;
                let cap = (left & own).count_ones() as i32;
                left &= !own;
                match self.graph.edges[from..].iter_mut().find(|e| e.to == j) {
                    Some(e) => e.cap += cap,
                    None => self.graph.edges.push(Edge { to: j, back: NONE, cap }),
                }
            }
        }
        self.graph.sink[i] = sink as i32;
        self.graph.first.push(self.graph.edges.len() as u32);
    }

    /// The bond holds: the wood over a cut is shared out all the same.
    fn holds(&self) -> Option<Stage> {
        let share = || {
            let low = (0..self.lumps.len() as u32).map(|i| self.lumps.height(i)).min().unwrap_or(0);
            Stage::Share(Share::new(&self.graph, &self.stem, |i| self.lumps.height(i) - low))
        };
        (!self.stem.is_empty()).then(share)
    }

    /// Do a unit of work.
    pub(super) fn step(&mut self, world: &World, land: &mut Land) -> Verdict {
        let all = self.lumps.len();
        if all == 0 || self.stem.is_empty() && self.flow >= self.limit {
            return Verdict::Held;
        }
        let next = match &mut self.stage {
            Stage::Flood => {
                for _ in 0..MET {
                    if self.next < self.lumps.len() {
                        self.flood(world, land);
                    }
                }
                (self.next == self.lumps.len()).then(|| {
                    self.next = 0;
                    Stage::Pair
                })
            }
            Stage::Pair => {
                let to = all.min(self.next + PASSED);
                (self.next..to).for_each(|i| self.graph.pair(i));
                self.next = to;
                (to == all).then(|| Stage::Levels(Levels::new(&self.graph)))
            }
            Stage::Levels(levels) => levels.step(&self.graph).then(|| match levels.nearest {
                NONE => Stage::Tear(Tear::new(&self.graph)),
                _ => Stage::Push(Push::new(&self.graph, std::mem::take(&mut levels.level))),
            }),
            Stage::Push(push) => {
                if !push.step(&mut self.graph, &mut self.flow, self.limit) {
                    None
                } else if self.flow < self.limit && self.rounds + 1 < ROUNDS {
                    self.rounds += 1;
                    Some(Stage::Levels(Levels::new(&self.graph)))
                } else {
                    let Some(share) = self.holds() else { return Verdict::Held };
                    Some(share)
                }
            }
            Stage::Tear(tear) => tear.step(&self.graph).then(|| Stage::Gather(std::mem::take(&mut tear.loose))),
            Stage::Share(share) => share.step(&self.graph).then(|| Stage::Gather(std::mem::take(&mut share.loose))),
            Stage::Gather(loose) => {
                self.next %= all;
                let to = all.min(self.next + PASSED);
                for i in (self.next..to).filter(|&i| loose[i]) {
                    let (b, cells) = self.lumps.cells(i as u32);
                    self.part.add(b, &cells);
                }
                self.next = to;
                if to == all {
                    return Verdict::Loose(std::mem::take(&mut self.part));
                }
                None
            }
        };
        if let Some(next) = next {
            self.stage = next;
        }
        Verdict::Working
    }
}
