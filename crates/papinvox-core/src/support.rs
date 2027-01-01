//! What a change to the world leaves without support.
//!
//! * Cells that share a face are connected; an edge or corner is no bond.
//! * What reaches the world's floor or land that is not loaded is held.
//! * The search ([`SupportJob`]) goes by the brick: which of its 512 cells
//!   stand on a solid column, what they are joined to in it and what that
//!   touches in the next one are a few operations on words. It tries "down"
//!   first, so that what is held is known after a few bricks.
//! * Parts that come loose become rigid bodies: see [`crate::body`] and
//!   [`crate::physics`].

mod bond;
mod bricks;
mod crown;
mod cubes;
pub mod fell;
pub(crate) mod parts;
mod pieces;
pub(crate) mod search;

pub(crate) use bricks::CellSet;
pub(crate) use pieces::{along_a_crack, freed, round_a_hole, round_a_hole_in_leaves};

use crate::bits::{and, any, less, meet, or, Bits};
use crate::material::{blocks_ray, is_foliage};
use crate::world::{ChangeSet, MaterialId, World};
use bricks::{first, Land};
pub(crate) use bricks::{flood, spill, WAYS};
use crown::Crown;
use glam::IVec3;
use std::sync::Arc;

#[cfg(test)]
pub type HashSet<T> = crate::fasthash::FastSet<T>;

/// The most cells one walk takes in, for the memory it needs: 600 m³ of solid
/// masonry, a castle. A part larger than that is taken for held. (What is held
/// is found so after a few bricks, however large it is.)
const MAX_WALK: usize = 300_000_000;

/// Does `m` hold anything up? Every solid but foliage: leaves, flowers and
/// reeds hang on the wood or ground they touch, but a crown leaning on a
/// neighbour's crown or on a slope does not keep a cut tree standing.
#[inline]
pub fn carries(m: MaterialId) -> bool {
    blocks_ray(m) && !is_foliage(m)
}

/// Runs (start, length) along +x joined where one continues the last.
pub fn merge_runs(runs: impl IntoIterator<Item = (IVec3, u32)>) -> Vec<(IVec3, u32)> {
    let mut out: Vec<(IVec3, u32)> = vec![];
    for (c, len) in runs {
        match out.last_mut() {
            Some((s, n)) if c == *s + IVec3::new(*n as i32, 0, 0) => *n += len,
            _ => out.push((c, len)),
        }
    }
    out
}

/// What a search starts from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Seeds {
    /// The cells that became air, and those that were put in, as runs.
    Change { removed: Vec<(IVec3, u32)>, placed: Vec<(IVec3, u32)> },
    /// The changes a work of several commands made; those that were put in
    /// are asked after only `on_place`. Once it has gone through them it
    /// goes by the cells.
    Work { changes: Vec<Arc<Change>>, on_place: bool },
    /// The cells to ask after, by the brick.
    Cells(Vec<(IVec3, Bits)>),
}

/// The cells a command of a work took away and those it put in, by the brick.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Change {
    pub removed: Vec<(IVec3, Bits)>,
    pub placed: Vec<(IVec3, Bits)>,
}

impl Change {
    /// None if nothing solid came or went.
    pub(crate) fn of(cs: &ChangeSet) -> Option<Arc<Self>> {
        let swaps = cs.by_brick();
        let mut out = Self::default();
        for s in swaps.iter().filter(|s| blocks_ray(s.old) != blocks_ray(s.new)) {
            let to = if blocks_ray(s.new) { &mut out.placed } else { &mut out.removed };
            match to.last_mut() {
                Some((b, cells)) if *b == s.brick => *cells = or(cells, &s.cells),
                _ => to.push((s.brick, s.cells)),
            }
        }
        (!out.removed.is_empty() || !out.placed.is_empty()).then(|| out.into())
    }

    /// Work units to go through it.
    fn units(&self) -> u64 {
        1 + (self.removed.len() + self.placed.len()) as u64 / 16
    }
}

/// A work whose changes are still to be gone through, as a checkpoint keeps
/// it.
pub(crate) struct WorkRecord {
    pub changes: Vec<Arc<Change>>,
    pub on_place: bool,
    /// How many of them it has gone through.
    pub known: usize,
    /// It still goes on: more is to come.
    pub going_on: bool,
}

/// The cells that became air, and those that were put in.
#[derive(Default)]
struct Changed {
    removed: CellSet,
    placed: CellSet,
    /// The changes of a work that are in it.
    known: usize,
}

impl Changed {
    fn add(&mut self, change: &Change, on_place: bool) {
        change.removed.iter().for_each(|(b, cells)| self.removed.add(*b, cells));
        if on_place {
            change.placed.iter().for_each(|(b, cells)| self.placed.add(*b, cells));
        }
        self.known += 1;
    }

    /// The cells next to a removal, and all that were put in.
    fn seeds(&self) -> Vec<(IVec3, Bits)> {
        let mut seeds = self.removed.rim();
        seeds.extend(self.placed.sorted());
        seeds
    }
}

impl Seeds {
    pub(crate) fn cells(&self) -> Vec<(IVec3, Bits)> {
        match self {
            Self::Change { removed, placed } => Changed { removed: CellSet::of_runs(removed), placed: CellSet::of_runs(placed), known: 0 }.seeds(),
            Self::Work { changes, on_place } => {
                let mut all = Changed::default();
                changes.iter().for_each(|c| all.add(c, *on_place));
                all.seeds()
            }
            Self::Cells(cells) => cells.clone(),
        }
    }
}

/// Cells joined to each other, spreading by the brick.
struct Piece {
    seen: CellSet,
    /// Cells found whose neighbours are yet to be looked at.
    open: Vec<(IVec3, Bits)>,
}

impl Piece {
    fn new(b: IVec3, cells: Bits) -> Self {
        let mut p = Self { seen: CellSet::default(), open: vec![] };
        p.join(b, cells);
        p
    }

    fn join(&mut self, b: IVec3, cells: Bits) {
        self.seen.add(b, &cells);
        self.open.push((b, cells));
    }
}

/// A walk in progress.
enum Walk {
    /// Cells that carry.
    Frame(Piece),
    /// The leaves that go with a frame that came loose.
    Crown(Box<Crown>),
    /// One side of a cut trunk against what it still touches.
    Bond(Box<bond::Bond>),
    /// Leaves by themselves: held if they reach a cell that carries.
    Leaves(Piece),
}

/// A support search that stops after any number of work units and goes on
/// at a later tick: a brick of seeds, a brick of a walk is one. It walks
/// from the cells next to what was removed, and (with support on placement)
/// from those put in; the parts it proves loose leave the world together
/// when it is done. It keeps a box of all it looked at, so that a solid
/// change elsewhere does not make it start over.
///
/// Only cells that [`carry`](carries) hold anything up. A loose frame
/// (wood, stone, planks) takes along the leaves nearer to it than to
/// anything else, and leaves left with nothing that carries fall on their own.
pub struct SupportJob {
    seeds: Seeds,
    /// The trunks its cuts went through.
    pub felled: Vec<fell::Felled>,
    /// Work units since the job (re)started: this many units run again on
    /// the same world give the same state (checkpoints).
    pub units: u64,
    pub budget_hits: u64,
    state: State,
}

#[derive(Default)]
struct State {
    /// The seeds' cells, once they are worked out, and after them those met
    /// on the way (leaves beyond a crown's reach).
    ask: Option<Vec<(IVec3, Bits)>>,
    /// What a work changed, as far as it was gone through.
    changed: Changed,
    next: usize,
    /// Sides of the cut weighed so far.
    weighed: usize,
    walk: Option<Walk>,
    land: Land,
    /// Cells proven held.
    held: CellSet,
    /// Leaves proven to hang on something that carries.
    hang: CellSet,
    /// The cells of the parts that came loose.
    loose: CellSet,
    found: Vec<CellSet>,
    done: bool,
}

impl SupportJob {
    /// A job for the cells that became air or water and those that were
    /// put in, as runs.
    pub fn new(removed: Vec<(IVec3, u32)>, placed: Vec<(IVec3, u32)>) -> Self {
        Self::from_seeds(Seeds::Change { removed, placed })
    }

    pub(crate) fn from_seeds(seeds: Seeds) -> Self {
        Self { seeds, felled: vec![], units: 0, budget_hits: 0, state: State::default() }
    }

    /// See to what an older job that has to start over was asked, too.
    pub(crate) fn take_over(&mut self, older: SupportJob) {
        // (the next blow into a cut is not a second one)
        let cuts = older.felled.into_iter().filter(|f| !self.felled.iter().any(|new| new.same(f)));
        let cuts: Vec<_> = cuts.collect();
        self.felled.splice(0..0, cuts);
        match (&mut self.seeds, older.seeds) {
            (Seeds::Change { removed, placed }, Seeds::Change { removed: before, placed: put }) => {
                removed.splice(0..0, before);
                placed.splice(0..0, put);
            }
            (seeds, before) => {
                let mut all = CellSet::default();
                before.cells().iter().chain(&seeds.cells()).for_each(|(b, cells)| all.add(*b, cells));
                *seeds = Seeds::Cells(all.sorted());
            }
        }
        self.restart();
    }

    pub(crate) fn of_work(&self) -> bool {
        matches!(self.seeds, Seeds::Work { .. })
    }

    /// The work it has yet to go through, for a checkpoint.
    pub(crate) fn work(&self) -> Option<WorkRecord> {
        let Seeds::Work { changes, on_place } = &self.seeds else { return None };
        Some(WorkRecord { changes: changes.clone(), on_place: *on_place, known: self.state.changed.known, going_on: false })
    }

    /// Go through the first `known` changes of a work, as it had by the
    /// checkpoint.
    pub(crate) fn go_through(&mut self, known: usize) {
        while self.state.changed.known < known && self.gather() > 0 {}
    }

    pub(crate) fn seeds(&self) -> &Seeds {
        &self.seeds
    }

    /// Forget all progress (a solid cell it depends on changed).
    pub fn restart(&mut self) {
        let far = self.units > 1000 || self.state.changed.known > 0;
        let old = std::mem::take(&mut self.state);
        (self.units, self.budget_hits) = (0, 0);
        if far {
            // (letting go of all it has seen can take a while)
            crate::crew::spawn(move || drop(old));
        }
    }

    pub fn done(&self) -> bool {
        self.state.done
    }

    /// Box of the cells whose change can alter the outcome; empty before any
    /// was looked at.
    pub fn read_box(&self) -> (IVec3, IVec3) {
        let land = &self.state.land;
        if land.lo.x > land.hi.x {
            return (land.lo, land.hi);
        }
        (land.lo - IVec3::ONE, land.hi + IVec3::ONE)
    }

    /// The cells of all the parts it found.
    pub(crate) fn loose(&self) -> &CellSet {
        &self.state.loose
    }

    /// The parts found.
    pub(crate) fn take_parts(&mut self) -> Vec<CellSet> {
        std::mem::take(&mut self.state.found)
    }

    /// Do `units` units of work (the last step may go a little past them);
    /// returns the units used.
    pub fn run(&mut self, world: &World, units: u64) -> u64 {
        let mut used = 0;
        while used < units && !self.done() {
            // (these are not units of what the seeds are asked)
            let on_the_way = self.gather();
            if on_the_way == 0 {
                let done = self.step(world);
                self.units += done;
                used += done;
            }
            used += on_the_way;
        }
        used
    }

    /// Go through the next change of a work. Returns the units that took,
    /// none if there is no more.
    fn gather(&mut self) -> u64 {
        let s = &mut self.state;
        let Seeds::Work { changes, on_place } = &self.seeds else { return 0 };
        let Some(change) = changes.get(s.changed.known).filter(|_| s.ask.is_none()) else { return 0 };
        s.changed.add(change, *on_place);
        change.units()
    }

    fn step(&mut self, world: &World) -> u64 {
        let s = &mut self.state;
        match s.walk.take() {
            None => return self.ask(world),
            Some(Walk::Frame(piece)) => {
                if s.spread_frame(world, piece) {
                    self.budget_hits += 1;
                }
            }
            Some(Walk::Leaves(piece)) => {
                if s.spread_leaves(world, piece) {
                    self.budget_hits += 1;
                }
            }
            Some(Walk::Crown(mut crown)) => {
                if crown.step(world, &mut s.land, &s.loose) {
                    let (part, beyond) = crown.finish();
                    s.come_loose(part);
                    s.ask.as_mut().expect("asked").extend(beyond);
                } else {
                    s.walk = Some(Walk::Crown(crown));
                }
            }
            Some(Walk::Bond(mut bond)) => {
                let verdict = bond.step(world, &mut s.land);
                match verdict {
                    bond::Verdict::Working => s.walk = Some(Walk::Bond(bond)),
                    bond::Verdict::Held => {}
                    bond::Verdict::Loose(part) => s.walk = Some(Walk::Crown(Box::new(Crown::new(part)))),
                }
            }
        }
        1
    }

    /// Ask after the next brick of seeds.
    fn ask(&mut self, world: &World) -> u64 {
        let s = &mut self.state;
        let Some(ask) = &s.ask else {
            let cells = if matches!(self.seeds, Seeds::Work { .. }) {
                // (should it have to start over it need not go there again)
                let cells = std::mem::take(&mut s.changed).seeds();
                self.seeds = Seeds::Cells(cells.clone());
                cells
            } else {
                self.seeds.cells()
            };
            let units = 1 + cells.len() as u64 / 16;
            s.ask = Some(cells);
            return units;
        };
        let Some(&(b, cells)) = ask.get(s.next) else {
            // the rest that was cut off a trunk, unless a side came loose
            let of = self.felled.get(s.weighed / 2);
            let loose = |f: &fell::Felled| f.sides.iter().flatten().any(|(b, cells)| meet(cells, &s.loose.of(*b)));
            match of {
                Some(f) if loose(f) => s.weighed = (s.weighed / 2 + 1) * 2,
                Some(f) => {
                    let side = s.weighed % 2;
                    s.walk = Some(Walk::Bond(Box::new(bond::Bond::new(world, &mut s.land, &f.sides[side], f.over(side)))));
                    s.weighed += 1;
                }
                None => s.done = true,
            }
            return 1;
        };
        let look = s.land.look(world, b);
        let (loose, held) = (s.loose.of(b), s.held.of(b));
        let carry = less(&look.carry, &loose);
        let mut left = less(&and(&cells, &carry), &or(&look.stands, &held));
        if any(&left) {
            // (most are joined to what stands right there in the brick)
            let more = flood(&or(&look.stands, &held), &carry);
            s.held.add(b, &more);
            left = less(&left, &more);
        }
        if let Some(one) = first(&left) {
            s.walk = Some(Walk::Frame(Piece::new(b, flood(&one, &carry))));
            return 1;
        }
        let leaf = less(&look.leaf, &loose);
        match first(&less(&and(&cells, &leaf), &s.hang.of(b))) {
            Some(one) => s.walk = Some(Walk::Leaves(Piece::new(b, flood(&one, &leaf)))),
            // (as long as a walk starts from it, it is asked again)
            None => s.next += 1,
        }
        1
    }
}

impl State {
    /// A part is loose. Leaves proven to hang so far may have hung on it.
    fn come_loose(&mut self, part: CellSet) {
        self.loose.union(&part);
        self.found.push(part);
        self.hang.clear();
    }

    /// The next brick of cells that carry. True if they are too many to be
    /// taken for loose.
    fn spread_frame(&mut self, world: &World, mut piece: Piece) -> bool {
        let Some((b, cells)) = piece.open.pop() else {
            self.walk = Some(Walk::Crown(Box::new(Crown::new(piece.seen))));
            return false;
        };
        // (down is put on last and so looked at first)
        for (way, d) in WAYS.into_iter().enumerate().rev() {
            let over = spill(&cells, way);
            if !any(&over) {
                continue;
            }
            let n = b + d;
            let look = self.land.look(world, n);
            let holds = or(&look.stands, &self.held.of(n));
            let carry = less(&look.carry, &self.loose.of(n));
            // (what was seen there has all it is joined to in the brick)
            let joined = flood(&less(&and(&over, &carry), &piece.seen.of(n)), &carry);
            if meet(&over, &holds) || meet(&joined, &holds) {
                self.held.union(&piece.seen);
                self.held.add(n, &joined);
                return false;
            }
            if any(&joined) {
                piece.join(n, joined);
            }
        }
        let many = piece.seen.len() > MAX_WALK;
        if many {
            self.held.union(&piece.seen);
        } else {
            self.walk = Some(Walk::Frame(piece));
        }
        many
    }

    /// The next brick of leaves: held as soon as they touch a cell that
    /// carries, or leaves that hang on one. True if they are too many.
    fn spread_leaves(&mut self, world: &World, mut piece: Piece) -> bool {
        let Some((b, cells)) = piece.open.pop() else {
            self.come_loose(piece.seen);
            return false;
        };
        let carry = less(&self.land.look(world, b).carry, &self.loose.of(b));
        let mut hangs = meet(&bricks::grow(&cells), &carry);
        for (way, d) in WAYS.into_iter().enumerate().rev() {
            let over = spill(&cells, way);
            if hangs || !any(&over) {
                continue;
            }
            let n = b + d;
            let (look, loose) = (self.land.look(world, n), self.loose.of(n));
            hangs = meet(&over, &or(&less(&look.carry, &loose), &self.hang.of(n)));
            let leaf = less(&look.leaf, &loose);
            let new = less(&and(&over, &leaf), &piece.seen.of(n));
            if !hangs && any(&new) {
                piece.join(n, flood(&new, &leaf));
            }
        }
        let many = piece.seen.len() > MAX_WALK;
        if hangs || many {
            self.hang.union(&piece.seen);
        } else {
            self.walk = Some(Walk::Leaves(piece));
        }
        many && !hangs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::*;
    use crate::world::EditShape;

    fn world() -> World {
        let mut w = World::new();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..3 {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        // ground slab at y 0..4
        w.apply_edit(1, EditShape::Box { min: IVec3::new(0, 0, 0), max: IVec3::new(96, 4, 64) }, STONE);
        w
    }

    #[test]
    fn what_a_blow_parts_from_the_land_is_told_from_what_still_holds() {
        let by_brick = |solid: &dyn Fn(IVec3) -> bool| {
            let bricks: Bricks = (-3..5)
                .flat_map(|z| (-3..5).flat_map(move |y| (-3..5).map(move |x| IVec3::new(x, y, z))))
                .map(|b| {
                    let mut own = crate::bits::NONE;
                    crate::bits::cells(crate::bits::ALL).filter(|c| solid(b * 8 + c)).for_each(|c| own[c.z as usize] |= 1 << (c.x + 8 * c.y));
                    (b, own)
                })
                .collect();
            bricks
        };
        type Bricks = crate::fasthash::FastMap<IVec3, Bits>;
        let set = |gone: &[IVec3]| CellSet::of_runs(&gone.iter().map(|&c| (c, 1)).collect::<Vec<_>>());
        let block =
            |a: IVec3, b: IVec3| (a.z..b.z).flat_map(move |z| (a.y..b.y).flat_map(move |y| (a.x..b.x).map(move |x| IVec3::new(x, y, z)))).collect::<Vec<_>>();
        // a slab in the air, cut across: one end is free, the other joins a post
        let slab = |c: IVec3| (0..20).contains(&c.x) && (0..4).contains(&c.y) && (0..4).contains(&c.z);
        let post = |c: IVec3| (16..20).contains(&c.x) && c.y < 4 && (0..4).contains(&c.z);
        let gone = set(&block(IVec3::new(8, 0, 0), IVec3::new(9, 4, 4)));
        let bricks = by_brick(&|c| (slab(c) || post(c)) && c.x != 8);
        let pieces = freed(&gone, 12, |b| bricks[&b]);
        assert_eq!(pieces.iter().map(|p| p.len()).collect::<Vec<_>>(), [8 * 16]);
        assert!(pieces[0].span().1.x < 8);
        // out of the bounds looked at, it counts as land
        assert!(freed(&gone, 4, |b| bricks[&b]).is_empty());

        // cell by cell, in rubble of all kinds
        let mut parted = 0;
        for seed in 0..60 {
            let (lo, hi) = (IVec3::new(2, 3, 4), IVec3::new(9 + seed as i32 % 7, 8, 12));
            let gone = block(lo, hi);
            let was = |c: &IVec3| c.cmpge(lo).all() && c.cmplt(hi).all();
            let of_ten = 3 + seed % 4;
            let solid = |c: IVec3| !was(&c) && crate::rng::hash2(crate::rng::hash2(seed, c.x, c.y), c.z, 0) % 10 < of_ten;
            let bricks = by_brick(&solid);
            let (a, b) = (lo - 6, hi - 1 + 6);
            let (mut seen, mut expected) = (HashSet::default(), vec![]);
            for start in gone.iter().flat_map(|&c| WAYS.map(|d| c + d)).filter(|&c| solid(c)) {
                if !seen.insert(start) {
                    continue;
                }
                let (mut open, mut own, mut holds) = (vec![start], vec![], false);
                while let Some(p) = open.pop() {
                    own.push(p);
                    for q in WAYS.map(|d| p + d).into_iter().filter(|&q| solid(q)) {
                        let out = q.cmplt(a).any() || q.cmpgt(b).any();
                        holds |= out;
                        if !out && seen.insert(q) {
                            open.push(q);
                        }
                    }
                }
                own.sort_unstable_by_key(|c| (c.z, c.y, c.x));
                expected.extend(Some(own).filter(|_| !holds));
            }
            expected.sort_by_key(|p| (p[0].z, p[0].y, p[0].x));
            let found = freed(&set(&gone), 6, |b| bricks[&b]);
            let found: Vec<Vec<IVec3>> = found
                .iter()
                .map(|p| {
                    let mut all: Vec<_> = p.sorted().into_iter().flat_map(|(b, m)| crate::bits::cells(m).map(move |c| b * 8 + c)).collect();
                    all.sort_unstable_by_key(|c| (c.z, c.y, c.x));
                    all
                })
                .collect();
            assert_eq!(found, expected, "seed {seed}");
            parted += found.len();
        }
        assert!(parted > 100, "{parted} pieces");
    }

    /// The parts a removal leaves loose.
    fn loose(w: &World, cs: &crate::world::ChangeSet) -> Vec<Vec<(IVec3, MaterialId)>> {
        let mut job = SupportJob::new(merge_runs(cs.runs.iter().map(|r| (r.start, r.len))), vec![]);
        while !job.done() {
            job.run(w, 1000);
        }
        job.take_parts().iter().map(|p| p.cells(w)).collect()
    }

    /// Random boxes in a heap, and a hole.
    fn heap(rng: &mut crate::rng::Rng, round: i32) -> (World, ChangeSet) {
        let mut w = world();
        for k in 0..70 {
            let at = IVec3::new(rng.range_i32(0, 90), rng.range_i32(2, 56), rng.range_i32(0, 60));
            let size = IVec3::new(rng.range_i32(1, 24), rng.range_i32(1, 14), rng.range_i32(1, 24));
            w.fill_box(at, (at + size).min(IVec3::new(96, 64, 64)), [STONE, PLANKS, AIR][k % 3]);
        }
        let at = IVec3::new(rng.range_i32(10, 80), rng.range_i32(8, 50), rng.range_i32(10, 50));
        let (_, cs) = w.apply_edit(9, EditShape::Sphere { center: at, radius: 6.0 + round as f32 % 14.0 }, AIR);
        (w, cs)
    }

    /// What is held, cell by cell from the floor and the edges.
    fn held(w: &World) -> HashSet<IVec3> {
        let mut held = HashSet::default();
        let mut stack: Vec<IVec3> = (0..64 * 64 * 96).map(|i| IVec3::new(i % 96, i / 96 % 64, i / 96 / 64)).collect();
        stack.retain(|&c| carries(w.material(c)) && WAYS.iter().any(|&d| !w.is_loaded(c + d)) && held.insert(c));
        while let Some(c) = stack.pop() {
            stack.extend(WAYS.map(|d| c + d).into_iter().filter(|&q| carries(w.material(q)) && held.insert(q)));
        }
        held
    }

    /// What is put in after a search looked holds up what it found if that is
    /// held by a plain walk then, and not because it lies there.
    #[test]
    fn what_was_put_in_since_holds_up_what_it_joins_to_something_that_stands() {
        let mut rng = crate::rng::Rng::new(5);
        let (mut propped, mut lies) = (0, 0);
        for round in 0..80 {
            let (mut w, cs) = heap(&mut rng, round);
            let runs = merge_runs(cs.runs.iter().filter(|r| r.old != AIR).map(|r| (r.start, r.len)));
            let asked = |w: &World| {
                let mut s = search::Search::new(SupportJob::new(runs.clone(), vec![]), 0);
                s.job.run(w, u64::MAX);
                s
            };
            // (without the boxes that hung in the air before)
            let (first, stands) = (asked(&w), held(&w));
            let all = (0..64 * 64 * 96).map(|i| IVec3::new(i % 96, i / 96 % 64, i / 96 / 64));
            let hung = all.filter(|c| carries(w.material(*c)) && !stands.contains(c) && !first.job.loose().contains(c));
            w.write_cells(&hung.map(|c| (c, AIR)).collect::<Vec<_>>());
            let mut s = asked(&w);
            let Some(start) = s.job.loose().start() else { continue };
            let (land, mut since) = (w.snapshot(), vec![]);
            // (every other time something is taken out as well)
            for k in 0..6 {
                let at = start + IVec3::new(rng.range_i32(-12, 12), rng.range_i32(-12, 12), rng.range_i32(-12, 12));
                let size = IVec3::new(rng.range_i32(1, 9), rng.range_i32(1, 20), rng.range_i32(1, 9));
                let (min, max) = (at.max(IVec3::ZERO), (at + size).min(IVec3::new(96, 64, 64)));
                let (_, cs) = w.apply_edit(20 + k, EditShape::Box { min, max }, if k % 3 == 2 && round % 2 == 1 { AIR } else { STONE });
                since.extend(cs.by_brick().iter().copied());
            }
            s.past = Some(search::Past::new(land.into(), since));
            let held = held(&w);
            let its: Vec<IVec3> = s.job.loose().sorted().into_iter().flat_map(|(b, m)| crate::bits::cells(m).map(move |c| b * 8 + c)).collect();
            let (holds, lain) = (its.iter().any(|c| held.contains(c)), !s.past.as_ref().unwrap().lies_on(s.job.loose()).is_empty());
            // (what was cut off meanwhile is not known to be loose)
            assert!(s.is_propped() == holds || round % 2 == 1 && !holds, "round {round}: {holds}");
            propped += u32::from(holds);
            lies += u32::from(lain && !holds);
        }
        assert!(propped > 8 && lies > 8, "{propped} held up, {lies} lain on");
    }

    /// In heaps of random boxes, what a dig leaves loose is what a plain walk
    /// from cell to cell does not find held; and a search in small steps,
    /// or run again from its units, comes to the same.
    #[test]
    fn a_dig_leaves_loose_what_reaches_nothing_that_stands() {
        let mut rng = crate::rng::Rng::new(3);
        let mut found = 0;
        for round in 0..60 {
            let (w, cs) = heap(&mut rng, round);
            let held = held(&w);
            let seeds = cs.cells().flat_map(|c| WAYS.map(|d| c.0 + d)).filter(|&q| carries(w.material(q)) && !held.contains(&q));
            let mut want = HashSet::default();
            let mut stack: Vec<IVec3> = seeds.filter(|&q| want.insert(q)).collect();
            while let Some(c) = stack.pop() {
                stack.extend(WAYS.map(|d| c + d).into_iter().filter(|&q| carries(w.material(q)) && want.insert(q)));
            }
            let runs = merge_runs(cs.runs.iter().filter(|r| r.old != AIR).map(|r| (r.start, r.len)));
            let (mut whole, mut steps) = (SupportJob::new(runs.clone(), vec![]), SupportJob::new(runs, vec![]));
            whole.run(&w, u64::MAX);
            while !steps.done() {
                steps.run(&w, 3);
                let mut again = SupportJob::from_seeds(Seeds::Cells(steps.seeds().cells()));
                again.run(&w, steps.units);
                assert_eq!((again.units, again.read_box(), again.done()), (steps.units, steps.read_box(), steps.done()));
                if steps.units > 60 {
                    steps.run(&w, u64::MAX);
                }
            }
            let parts = |mut j: SupportJob| j.take_parts().iter().map(|p| p.cells(&w)).collect::<Vec<_>>();
            let whole = parts(whole);
            assert_eq!(whole, parts(steps));
            let got: HashSet<IVec3> = whole.iter().flatten().map(|c| c.0).collect();
            assert!(got == want, "round {round}: {} cells loose, {} by the plain walk", got.len(), want.len());
            assert_eq!(got.len(), whole.iter().map(Vec::len).sum::<usize>(), "no cell is in two parts");
            found += whole.len();
        }
        assert!(found > 40, "{found} parts in all");
    }

    /// A house weighs more than a tree: a part is found loose however large
    /// it is.
    #[test]
    fn a_whole_building_comes_loose() {
        let mut w = World::new();
        let n = 10;
        (0..n * n * n).for_each(|i| {
            w.ensure_chunk(IVec3::new(i % n, i / n % n, i / n / n));
        });
        w.fill_box(IVec3::ZERO, IVec3::new(320, 8, 320), STONE);
        w.fill_box(IVec3::new(8, 40, 8), IVec3::new(312, 300, 312), STONE);
        w.fill_box(IVec3::new(150, 8, 150), IVec3::new(170, 40, 170), STONE);
        let (_, cs) = w.apply_edit(2, EditShape::Box { min: IVec3::new(150, 20, 150), max: IVec3::new(170, 21, 170) }, AIR);
        let mut job = SupportJob::new(merge_runs(cs.runs.iter().map(|r| (r.start, r.len))), vec![]);
        job.run(&w, u64::MAX);
        let parts = job.take_parts();
        assert_eq!(parts.iter().map(CellSet::len).collect::<Vec<_>>(), [304 * 260 * 304 + 20 * 20 * 19]);
        assert_eq!(job.budget_hits, 0);
    }

    /// Two-support beam: cut one → fixed; cut both → one moving component.
    #[test]
    fn two_anchor_beam() {
        let mut w = world();
        // posts at x=10 and x=40, beam across at y=20
        w.apply_edit(2, EditShape::Box { min: IVec3::new(10, 4, 10), max: IVec3::new(12, 20, 12) }, LOG);
        w.apply_edit(3, EditShape::Box { min: IVec3::new(40, 4, 10), max: IVec3::new(42, 20, 12) }, LOG);
        w.apply_edit(4, EditShape::Box { min: IVec3::new(8, 20, 10), max: IVec3::new(44, 22, 12) }, PLANKS);
        let (_, cs) = w.apply_edit(5, EditShape::Box { min: IVec3::new(10, 8, 10), max: IVec3::new(12, 9, 12) }, AIR);
        assert!(loose(&w, &cs).is_empty());
        let (_, cs) = w.apply_edit(6, EditShape::Box { min: IVec3::new(40, 8, 10), max: IVec3::new(42, 9, 12) }, AIR);
        let parts = loose(&w, &cs);
        assert_eq!(parts.len(), 1, "beam + upper post stubs form one component");
        // beam 36*2*2 + two post stubs 2*2*11
        assert_eq!(parts[0].len(), 36 * 2 * 2 + 2 * (2 * 2 * 11));
    }

    /// Corner-only contact is not a bond.
    #[test]
    fn corner_contact_is_not_support() {
        let mut w = world();
        w.apply_edit(2, EditShape::Box { min: IVec3::new(20, 4, 20), max: IVec3::new(22, 10, 22) }, STONE);
        // a cube that touches the pillar's top only along an edge, once the
        // cell that joined them is gone
        w.apply_edit(3, EditShape::Box { min: IVec3::new(22, 10, 22), max: IVec3::new(25, 13, 25) }, crate::material::ids::BRICK);
        let (_, cs) = w.apply_edit(4, EditShape::Cell(IVec3::new(22, 10, 22)), AIR);
        assert_eq!(loose(&w, &cs)[0].len(), 26);
    }

    /// Leaves hold nothing up: a tree whose crown leans on its neighbour's
    /// crown and on a curtain of leaves down to the ground still falls when
    /// its trunk is cut. It takes the leaves nearer to it than to anything
    /// else, counted by the cube of 4³ (its whole crown, none of the
    /// neighbour's, the top of the curtain), and no foliage is left hanging on
    /// nothing.
    #[test]
    fn leaves_hold_nothing_up() {
        let mut w = world();
        let box_ = |w: &mut World, op, min: [i32; 3], max: [i32; 3], m| {
            w.apply_edit(op, EditShape::Box { min: IVec3::from(min), max: IVec3::from(max) }, m);
        };
        // two crowns meeting at x = 30, mirrored about x = 29.5, and a curtain
        box_(&mut w, 2, [14, 24, 25], [30, 36, 39], LEAVES);
        box_(&mut w, 3, [30, 24, 25], [46, 36, 39], LEAVES_BIRCH);
        box_(&mut w, 4, [15, 4, 31], [17, 24, 33], LEAVES_PINK);
        box_(&mut w, 5, [20, 4, 31], [22, 32, 33], LOG);
        box_(&mut w, 6, [38, 4, 31], [40, 32, 33], LOG);
        let (_, cs) = w.apply_edit(7, EditShape::Box { min: IVec3::new(20, 10, 31), max: IVec3::new(22, 11, 33) }, AIR);
        let parts = loose(&w, &cs);
        assert_eq!(parts.len(), 1, "the cut tree falls");
        let count = |m| parts[0].iter().filter(|c| c.1 == m).count();
        assert_eq!(count(LOG), 2 * 2 * 21, "the trunk above the cut");
        assert_eq!(count(LEAVES), 16 * 12 * 14 - 2 * 8 * 2, "its whole crown (less the trunk inside it)");
        let theirs = |c: &&(IVec3, MaterialId)| c.1 == LEAVES_BIRCH && c.0.x >= 32;
        assert_eq!(parts[0].iter().filter(theirs).count(), 0, "none of the neighbour's past the cubes that hold leaves of both");
        assert!(count(LEAVES_PINK) > 0 && count(LEAVES_PINK) < 2 * 2 * 20, "the top of the curtain");
        let runs: Vec<(IVec3, u32, MaterialId)> = parts[0].iter().map(|&(c, _)| (c, 1, AIR)).collect();
        w.write_runs(&runs);
        assert_eq!(w.material(IVec3::new(15, 4, 31)), LEAVES_PINK, "the foot of the curtain stays");
        // every leaf left touches something that carries, through leaves
        let mut seen = HashSet::default();
        for y in 4..40 {
            for z in 20..44 {
                for x in 10..50 {
                    let c = IVec3::new(x, y, z);
                    if !is_foliage(w.material(c)) || !seen.insert(c) {
                        continue;
                    }
                    let (mut stack, mut held) = (vec![c], false);
                    while let Some(p) = stack.pop() {
                        for d in WAYS {
                            let q = p + d;
                            let m = w.material(q);
                            held |= carries(m);
                            if is_foliage(m) && seen.insert(q) {
                                stack.push(q);
                            }
                        }
                    }
                    assert!(held, "leaves at {c} hang on nothing");
                }
            }
        }
    }
}
