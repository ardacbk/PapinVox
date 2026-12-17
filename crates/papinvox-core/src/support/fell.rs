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
//! The graph's nodes are runs of cells in a brick row, the edges the faces
//! two runs share, the source the fresh cut and the sink whatever stands by
//! itself. The flow stops as soon as it shows that the bond holds.

use super::{carries, column_anchored_low, is_foliage, CellSet, ColumnMemo, NEIGH};
use crate::fasthash::FastMap;
use crate::field::terrain;
use crate::world::{cell_index_in_brick, MaterialId, Voxel, World, AIR};
use glam::IVec3;

/// A trunk cut all the way through: its cross-section on either side of the
/// cut and the direction of the blow.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Felled {
    pub sides: [Vec<IVec3>; 2],
    pub dir: IVec3,
}

impl Felled {
    /// The two faces of a cut across `axis` that took out `removed` (runs).
    pub fn new(world: &World, removed: &[(IVec3, u32)], axis: usize, dir: IVec3) -> Self {
        let mut gone = CellSet::default();
        let cells = || removed.iter().flat_map(|&(c, n)| (0..n as i32).map(move |k| c + IVec3::X * k));
        for c in cells() {
            gone.insert(c);
        }
        let face = |d: IVec3| -> Vec<IVec3> {
            let face: Vec<IVec3> = cells().map(|c| c + d).filter(|c| !gone.contains(c) && wood(world.material(*c))).collect();
            // the last blow takes out a sliver of a notch cut before: the
            // trunk is whole again a little further on
            let sections: Vec<Vec<IVec3>> = (0..=6).map(|k| section(world, face.iter().map(|&c| c + d * k * crate::res()), axis)).collect();
            let most = sections.iter().map(Vec::len).max().unwrap_or(0);
            sections.into_iter().find(|s| 10 * s.len() >= 9 * most).unwrap_or_default()
        };
        Self { sides: [face(IVec3::AXES[axis]), face(-IVec3::AXES[axis])], dir }
    }

    /// Is side `i` the part over the cut, as opposed to the stump?
    pub fn over(&self, i: usize) -> bool {
        let height = |s: &[IVec3]| s.iter().map(|c| c.y as i64).sum::<i64>() as f32 / s.len().max(1) as f32;
        !self.sides[i].is_empty() && (self.sides[1 - i].is_empty() || height(&self.sides[i]) > height(&self.sides[1 - i]) + 1.0)
    }
}

/// The wood joined to `seeds` in the plane across `axis` (trunks up to 3 m).
fn section(world: &World, seeds: impl Iterator<Item = IVec3>, axis: usize) -> Vec<IVec3> {
    let mut seen = CellSet::default();
    let mut found: Vec<IVec3> = seeds.filter(|&c| wood(world.material(c)) && seen.insert(c)).collect();
    let Some(&first) = found.first() else { return found };
    let mut next = 0;
    while let Some(&c) = found.get(next) {
        next += 1;
        for d in NEIGH {
            let q = c + d;
            if d[axis] == 0 && (q - first).abs().max_element() <= 15 * crate::res() && wood(world.material(q)) && seen.insert(q) {
                found.push(q);
            }
        }
    }
    found
}

/// The wood of a tree, as opposed to posts and planks.
fn wood(m: MaterialId) -> bool {
    use crate::material::ids::{BEAM_X, BEAM_Z, PLANKS, POST};
    crate::field::timber(m) && !matches!(m, PLANKS | POST | BEAM_X | BEAM_Z)
}

/// Share of the trunk's cross-section a bond needs to hold a part, in percent.
const HOLDS: usize = 80;
/// Runs looked at at most; whatever lies beyond counts as standing.
const REACH: usize = 160_000;
/// Rounds of flow at most: what carries on after them is bound well enough.
const ROUNDS: u32 = 24;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Edge {
    to: u32,
    back: u32,
    cap: i32,
}

enum Stage {
    Flood,
    Flow,
    /// Share the wood out between the cut stem and the standing ones.
    Share,
    Gather,
}

/// The weighing of one side of a cut, in steps of bounded work.
pub(super) struct Bond {
    stage: Stage,
    /// Runs found: first cell and length.
    runs: Vec<(IVec3, i32)>,
    at: FastMap<IVec3, u32>,
    next: usize,
    /// Edges per run, in order: `edges[first[i]..first[i + 1]]`.
    first: Vec<u32>,
    edges: Vec<Edge>,
    source: Vec<i32>,
    sink: Vec<i32>,
    level: Vec<u32>,
    flow: i32,
    rounds: u32,
    limit: i32,
    /// The runs of the cut trunk's section, when it is the part over the cut.
    stem: Vec<u32>,
    /// The runs on the falling side.
    loose: Vec<bool>,
    cells: Vec<(IVec3, MaterialId)>,
    seen: CellSet,
    leaves: Vec<IVec3>,
    leaf_seen: CellSet,
    pub(super) lo: IVec3,
    pub(super) hi: IVec3,
}

pub(super) enum Verdict {
    Working(u64),
    Held,
    /// Cells with their materials, the same as a set and the leaves touching them.
    Loose(Vec<(IVec3, MaterialId)>, CellSet, Vec<IVec3>),
}

impl Bond {
    pub(super) fn new(world: &World, face: &[IVec3], over: bool) -> Self {
        let mut b = Self {
            stage: Stage::Flood,
            runs: vec![],
            at: FastMap::default(),
            next: 0,
            first: vec![0],
            edges: vec![],
            source: vec![],
            sink: vec![],
            level: vec![],
            flow: 0,
            rounds: 0,
            limit: (face.len() * HOLDS / 100).max(1) as i32,
            stem: vec![],
            loose: vec![],
            cells: vec![],
            seen: CellSet::default(),
            leaves: vec![],
            leaf_seen: CellSet::default(),
            lo: IVec3::MAX,
            hi: IVec3::MIN,
        };
        for &c in face {
            if wood(world.material(c)) {
                let i = b.run(world, c);
                b.source[i as usize] += 1;
            }
        }
        if over {
            b.stem = (0..b.runs.len() as u32).collect();
        }
        b
    }

    /// The run holding `c`, found or new.
    fn run(&mut self, world: &World, c: IVec3) -> u32 {
        if let Some(&i) = self.at.get(&c) {
            return i;
        }
        let brick = world.brick(c >> 3).expect("loaded wood");
        let row = cell_index_in_brick(c) - (c.x & 7) as usize;
        let (mut a, mut b) = (c.x & 7, c.x & 7);
        while a > 0 && carries(brick.get(row + a as usize - 1)) {
            a -= 1;
        }
        while b < 7 && carries(brick.get(row + b as usize + 1)) {
            b += 1;
        }
        let start = c - IVec3::X * ((c.x & 7) - a);
        let i = self.runs.len() as u32;
        self.runs.push((start, b - a + 1));
        self.source.push(0);
        self.sink.push(0);
        for k in 0..=b - a {
            self.at.insert(start + IVec3::X * k, i);
        }
        self.lo = self.lo.min(start);
        self.hi = self.hi.max(start + IVec3::X * (b - a));
        i
    }

    /// The edges of the next run. A run that stands by itself is no node: the
    /// faces towards it lead to the sink.
    fn flood(&mut self, world: &World, anchor_y: i32, memo: &mut ColumnMemo) {
        let i = self.next;
        self.next += 1;
        let (start, len) = self.runs[i];
        let from = self.edges.len();
        for d in NEIGH {
            let cells = if d.x > 0 {
                len - 1..len
            } else if d.x < 0 {
                0..1
            } else {
                0..len
            };
            for k in cells {
                let q = start + IVec3::X * k + d;
                self.lo = self.lo.min(q);
                self.hi = self.hi.max(q);
                let m = match world.get(q) {
                    Voxel::Unloaded => {
                        self.sink[i] += 1;
                        continue;
                    }
                    Voxel::Air => continue,
                    Voxel::Solid(m) => m,
                };
                if !carries(m) {
                    continue;
                }
                let known = self.at.get(&q).copied();
                let stands = |memo: &mut ColumnMemo, low: &mut i32| terrain(m) || q.y <= anchor_y || column_anchored_low(world, q, anchor_y, memo, low);
                let mut low = q.y;
                if known.is_none() && (self.runs.len() >= REACH || stands(memo, &mut low)) {
                    self.sink[i] += 1;
                    self.lo.y = self.lo.y.min(low);
                    continue;
                }
                let j = known.unwrap_or_else(|| self.run(world, q));
                match self.edges[from..].iter_mut().find(|e| e.to == j) {
                    Some(e) => e.cap += 1,
                    None => self.edges.push(Edge { to: j, back: NONE, cap: 1 }),
                }
            }
        }
        self.first.push(self.edges.len() as u32);
    }

    /// Pair every edge with the one the other way. Both were counted over
    /// the same faces, but for runs met as standing from one side only.
    fn pair(&mut self) {
        for i in 0..self.runs.len() {
            for e in self.first[i] as usize..self.first[i + 1] as usize {
                if self.edges[e].back != NONE {
                    continue;
                }
                let j = self.edges[e].to as usize;
                let back = (self.first[j] as usize..self.first[j + 1] as usize).find(|&b| self.edges[b].to as usize == i);
                if let Some(b) = back {
                    self.edges[e].back = b as u32;
                    self.edges[b].back = e as u32;
                }
            }
        }
    }

    fn out(&self, i: usize) -> std::ops::Range<usize> {
        self.first[i] as usize..self.first[i + 1] as usize
    }

    /// One round of shortest paths. False when none is left.
    fn round(&mut self) -> bool {
        self.level.clear();
        self.level.resize(self.runs.len(), NONE);
        let mut queue: Vec<u32> = (0..self.runs.len() as u32).filter(|&i| self.source[i as usize] > 0).collect();
        for &i in &queue {
            self.level[i as usize] = 0;
        }
        let mut read = 0;
        let mut last = NONE;
        while let Some(&i) = queue.get(read) {
            read += 1;
            let i = i as usize;
            if self.level[i] >= last {
                break;
            }
            if self.sink[i] > 0 {
                last = self.level[i];
                continue;
            }
            for e in self.out(i) {
                let Edge { to, cap, .. } = self.edges[e];
                if cap > 0 && self.level[to as usize] == NONE {
                    self.level[to as usize] = self.level[i] + 1;
                    queue.push(to);
                }
            }
        }
        if last == NONE {
            return false;
        }
        // blocking flow: walk down the levels, remembering the edge each run is at
        let mut at: Vec<u32> = self.first[..self.runs.len()].to_vec();
        for s in 0..self.runs.len() {
            while self.source[s] > 0 && self.level[s] == 0 && self.flow < self.limit {
                let mut path: Vec<usize> = vec![];
                let mut i = s;
                loop {
                    if self.sink[i] > 0 {
                        break;
                    }
                    let end = self.first[i + 1];
                    let step = (at[i]..end).find(|&e| {
                        let e = self.edges[e as usize];
                        e.cap > 0 && e.back != NONE && self.level[e.to as usize] == self.level[i] + 1
                    });
                    if let Some(e) = step {
                        at[i] = e;
                        path.push(e as usize);
                        i = self.edges[e as usize].to as usize;
                    } else {
                        // a dead end: never come here again
                        self.level[i] = NONE;
                        let Some(e) = path.pop() else { break };
                        i = self.edges[self.edges[e].back as usize].to as usize;
                    }
                }
                if self.level[s] == NONE {
                    break;
                }
                let push = path.iter().map(|&e| self.edges[e].cap).fold(self.source[s].min(self.sink[i]), i32::min);
                for &e in &path {
                    self.edges[e].cap -= push;
                    let b = self.edges[e].back as usize;
                    self.edges[b].cap += push;
                }
                self.source[s] -= push;
                self.sink[i] -= push;
                self.flow += push;
            }
        }
        true
    }

    /// Everything that no longer leads to the sink falls.
    fn part(&mut self) {
        let mut held: Vec<bool> = self.sink.iter().map(|&s| s > 0).collect();
        let mut open: Vec<u32> = (0..self.runs.len() as u32).filter(|&i| held[i as usize]).collect();
        while let Some(i) = open.pop() {
            for e in self.out(i as usize) {
                let Edge { to, back, .. } = self.edges[e];
                if back != NONE && self.edges[back as usize].cap > 0 && !held[to as usize] {
                    held[to as usize] = true;
                    open.push(to);
                }
            }
        }
        self.loose = held.into_iter().map(|h| !h).collect();
        self.next = 0;
    }

    /// Every run goes with the stem it is closest to along the wood, counted
    /// from the ground: both the cut and the standing stems start at their
    /// height. Ties stand.
    fn share(&mut self) {
        let floor = self.lo.y;
        let mut queue: Vec<Vec<(u32, bool)>> = vec![];
        let mut put = |d: usize, i: u32, falls: bool| {
            if queue.len() <= d {
                queue.resize(d + 1, vec![]);
            }
            queue[d].push((i, falls));
        };
        for i in 0..self.runs.len() as u32 {
            if self.sink[i as usize] > 0 {
                put((self.runs[i as usize].0.y - floor) as usize, i, false);
            }
        }
        for &i in &self.stem {
            put((self.runs[i as usize].0.y - floor) as usize, i, true);
        }
        self.loose = vec![false; self.runs.len()];
        let mut done = vec![false; self.runs.len()];
        let mut d = 0;
        while d < queue.len() {
            let mut k = 0;
            while let Some(&(i, falls)) = queue[d].get(k) {
                k += 1;
                let i = i as usize;
                if std::mem::replace(&mut done[i], true) {
                    continue;
                }
                self.loose[i] = falls;
                if queue.len() <= d + 1 {
                    queue.push(vec![]);
                }
                for e in self.out(i) {
                    let to = self.edges[e].to;
                    if !done[to as usize] {
                        queue[d + 1].push((to, falls));
                    }
                }
            }
            queue[d] = vec![];
            d += 1;
        }
        self.next = 0;
    }

    /// Take the next falling run and note the leaves it touches.
    fn gather(&mut self, world: &World) {
        let i = self.next;
        self.next += 1;
        if !self.loose[i] {
            return;
        }
        let (start, len) = self.runs[i];
        for k in 0..len {
            let c = start + IVec3::X * k;
            self.seen.insert(c);
            self.cells.push((c, world.material(c)));
            for d in NEIGH {
                let q = c + d;
                let m = world.material(q);
                if m != AIR && is_foliage(m) && self.leaf_seen.insert(q) {
                    self.leaves.push(q);
                }
            }
        }
    }

    pub(super) fn step(&mut self, world: &World, anchor_y: i32, memo: &mut ColumnMemo) -> Verdict {
        match self.stage {
            Stage::Flood if self.runs.is_empty() => Verdict::Held,
            Stage::Flood if self.next < self.runs.len() => {
                self.flood(world, anchor_y, memo);
                Verdict::Working(1)
            }
            Stage::Flood => {
                self.pair();
                self.stage = Stage::Flow;
                Verdict::Working(1 + self.runs.len() as u64 / 16)
            }
            Stage::Flow => {
                let more = self.round();
                self.rounds += 1;
                if self.flow >= self.limit || (more && self.rounds >= ROUNDS) {
                    if self.stem.is_empty() {
                        return Verdict::Held;
                    }
                    self.stage = Stage::Share;
                    return Verdict::Working(1);
                }
                if !more {
                    self.part();
                    self.stage = Stage::Gather;
                }
                Verdict::Working(1 + self.runs.len() as u64 / 8)
            }
            Stage::Share => {
                self.share();
                self.stage = Stage::Gather;
                Verdict::Working(1 + self.runs.len() as u64 / 8)
            }
            Stage::Gather if self.next < self.runs.len() => {
                self.gather(world);
                Verdict::Working(1)
            }
            Stage::Gather => Verdict::Loose(std::mem::take(&mut self.cells), std::mem::take(&mut self.seen), std::mem::take(&mut self.leaves)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{DIRT, LEAVES, LOG};
    use crate::support::SupportJob;

    /// Two trunks of 6 x 6 cells, 14 cells apart, their tops joined by a
    /// branch `thick` cells square. The first is cut at height 10.
    fn cut(thick: i32) -> Vec<Vec<(IVec3, MaterialId)>> {
        let mut w = World::with_chunks(IVec3::new(2, 2, 1));
        w.fill_box(IVec3::ZERO, IVec3::new(64, 4, 32), DIRT);
        w.fill_box(IVec3::new(10, 4, 10), IVec3::new(16, 40, 16), LOG);
        w.fill_box(IVec3::new(30, 4, 10), IVec3::new(36, 40, 16), LOG);
        w.fill_box(IVec3::new(16, 30, 10), IVec3::new(30, 30 + thick, 10 + thick), LOG);
        w.fill_box(IVec3::new(9, 40, 9), IVec3::new(17, 46, 17), LEAVES);
        let gap = EditBox(IVec3::new(10, 10, 10), IVec3::new(16, 12, 16));
        w.fill_box(gap.0, gap.1, AIR);
        let removed: Vec<(IVec3, u32)> = (gap.0.z..gap.1.z).flat_map(|z| (gap.0.y..gap.1.y).map(move |y| (IVec3::new(10, y, z), 6))).collect();
        let mut job = SupportJob::new(&removed, vec![], 100_000);
        job.felled = Some(Felled::new(&w, &removed, 1, IVec3::X * 64));
        let mut small = SupportJob::new(&removed, vec![], 100_000);
        small.felled = job.felled.clone();
        while !job.done() {
            job.run(&w, 0, 1_000_000);
        }
        // the same in small steps, as it is spread over ticks
        while !small.done() {
            small.run(&w, 0, 3);
        }
        let parts = job.take_parts();
        assert_eq!(parts, small.take_parts());
        parts
    }

    struct EditBox(IVec3, IVec3);

    #[test]
    fn a_cut_tree_tears_off_the_branch_of_its_neighbour() {
        let parts = cut(2);
        assert_eq!(parts.len(), 1, "the tree came loose");
        let p = &parts[0];
        assert!(p.iter().all(|(c, _)| c.x < 30 && c.y >= 12), "the neighbour and the stump stay whole");
        assert_eq!(p.iter().filter(|(c, m)| *m == LOG && c.x < 16).count(), 6 * 6 * 28);
        assert_eq!(p.iter().filter(|(_, m)| *m == LEAVES).count(), 8 * 8 * 6, "its leaves go along");
    }

    #[test]
    fn stems_grown_together_are_shared_out() {
        let parts = cut(6);
        assert_eq!(parts.len(), 1, "the cut stem comes down all the same");
        let logs = |lo: i32, hi: i32| parts[0].iter().filter(|(c, m)| *m == LOG && (lo..hi).contains(&c.x)).count();
        assert_eq!(logs(0, 16), 6 * 6 * 28, "all of it");
        assert_eq!(logs(30, 64), 0, "the other one stands");
        assert!(parts[0].iter().all(|(c, _)| c.y >= 12), "and so does the stump");
    }
}
