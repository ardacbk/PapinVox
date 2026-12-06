//! P07 (core part) — support / detachment and a temporary kinematic fall.
//!
//! * Face-sharing solid cells are connected; edge/corner contact is not a bond.
//! * Anchors: the world floor (y == `anchor_y`) and any unloaded neighbour
//!   (unknown support ⇒ keep the part fixed, per the plan).
//! * Search is a depth-first walk that tries "down" first, so a supported
//!   cell usually proves support in ~height steps instead of flooding terrain.
//! * Detached parts become rigid bodies: see [`crate::body`] and [`crate::physics`].

pub use crate::fasthash::CellHasher;
use crate::material::blocks_ray;
use crate::world::{Brick, MaterialId, World, BRICK};
use glam::IVec3;
use std::hash::BuildHasherDefault;

pub type HashSet<T> = std::collections::HashSet<T, BuildHasherDefault<CellHasher>>;

/// What straight-down column checks already showed, per (x, z):
/// * `gap`: (gap y, top y): every cell in `gap+1 ..= top` sits on the same
///   solid run that ends in a gap, so its column fails too;
/// * `solid`: (bottom y, top y) of a run proven solid and anchored at its
///   bottom (the floor or unloaded space): every cell in it is anchored.
#[derive(Default)]
pub struct ColumnMemo {
    gap: std::collections::HashMap<(i32, i32), (i32, i32), BuildHasherDefault<CellHasher>>,
    solid: std::collections::HashMap<(i32, i32), (i32, i32), BuildHasherDefault<CellHasher>>,
}

/// Exact shortcut: is the straight column below `p` solid down to the floor
/// (or into unloaded space)? A vertical run of solid cells is face-connected,
/// so this proves `p` anchored. Uniform solid bricks are skipped whole.
fn column_anchored(world: &World, p: IVec3, anchor_y: i32, memo: &mut ColumnMemo) -> bool {
    column_anchored_low(world, p, anchor_y, memo, &mut 0)
}

/// [`column_anchored`] that also lowers `low` to the lowest y it read.
fn column_anchored_low(world: &World, p: IVec3, anchor_y: i32, memo: &mut ColumnMemo, low: &mut i32) -> bool {
    let in_solid = |memo: &ColumnMemo, y: i32| memo.solid.get(&(p.x, p.z)).copied().filter(|&(lo, hi)| y >= lo && y <= hi);
    if in_solid(memo, p.y).is_some() {
        return true;
    }
    if let Some(&(gap, top)) = memo.gap.get(&(p.x, p.z)) {
        if p.y > gap && p.y <= top {
            return false;
        }
    }
    let mut y = p.y;
    // cells p.y down to `lo` are solid and anchored at `lo`
    let ok = |memo: &mut ColumnMemo, lo: i32| {
        let e = memo.solid.entry((p.x, p.z)).or_insert((lo, p.y));
        if e.0 == lo {
            e.1 = e.1.max(p.y);
        } else {
            *e = (lo, p.y);
        }
        true
    };
    let fail = |memo: &mut ColumnMemo, gap: i32| {
        let e = memo.gap.entry((p.x, p.z)).or_insert((gap, p.y));
        if e.0 == gap {
            e.1 = e.1.max(p.y);
        } else {
            *e = (gap, p.y);
        }
        false
    };
    loop {
        *low = (*low).min(y);
        if y <= anchor_y {
            return ok(memo, y);
        }
        if let Some((lo, _)) = in_solid(memo, y) {
            *low = (*low).min(lo);
            return ok(memo, lo);
        }
        let q = IVec3::new(p.x, y, p.z);
        let gb = q.div_euclid(IVec3::splat(BRICK));
        match world.brick(gb) {
            None => return ok(memo, y),
            Some(Brick::Empty) => return fail(memo, y),
            Some(Brick::Uniform(m)) => {
                if !blocks_ray(*m) {
                    return fail(memo, y);
                }
                y = gb.y * BRICK - 1;
            }
            Some(b) => {
                let l = q - gb * BRICK;
                if !blocks_ray(b.get((l.x + l.y * BRICK + l.z * BRICK * BRICK) as usize)) {
                    return fail(memo, y);
                }
                y -= 1;
            }
        }
    }
}

const NEIGH: [IVec3; 6] = [
    IVec3::new(0, -1, 0), // down first
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
    IVec3::new(0, 1, 0),
];

#[derive(Debug, Clone, PartialEq)]
pub enum Support {
    Anchored,
    /// Detached component (cells sorted for determinism).
    Detached(Vec<IVec3>),
    /// Work budget exhausted: treated as supported, retried later.
    BudgetExceeded,
}

pub fn is_bonding(m: MaterialId) -> bool {
    blocks_ray(m)
}

/// Explore the component containing `start`.
pub fn component(world: &World, start: IVec3, anchor_y: i32, budget: usize) -> Support {
    component_cached(world, start, anchor_y, budget, &mut HashSet::default(), &mut ColumnMemo::default())
}

/// Like [`component`], but reuses and extends a set of cells already proven
/// to be anchored (or given up on: over budget), so many seeds from one edit
/// share the work.
pub fn component_cached(world: &World, start: IVec3, anchor_y: i32, budget: usize, anchored: &mut HashSet<IVec3>, memo: &mut ColumnMemo) -> Support {
    if anchored.contains(&start) {
        return Support::Anchored;
    }
    if !is_bonding(world.material(start)) {
        return Support::Detached(vec![]);
    }
    // the walk's first step, without allocating: most seeds stand on a column
    if start.y <= anchor_y || column_anchored(world, start, anchor_y, memo) {
        anchored.insert(start);
        return Support::Anchored;
    }
    let mut seen: HashSet<IVec3> = HashSet::default();
    let mut stack = vec![start];
    seen.insert(start);
    while let Some(p) = stack.pop() {
        if p.y <= anchor_y || column_anchored(world, p, anchor_y, memo) {
            anchored.extend(seen);
            return Support::Anchored;
        }
        if seen.len() > budget {
            // Over budget counts as supported; remember the cells so other
            // seeds on the same part stop at once instead of walking it again.
            anchored.extend(seen);
            return Support::BudgetExceeded;
        }
        // push in reverse so that NEIGH[0] (down) is popped first
        for d in NEIGH.iter().rev() {
            let q = p + *d;
            if seen.contains(&q) {
                continue;
            }
            let v = world.get(q);
            if v == crate::world::Voxel::Unloaded || anchored.contains(&q) {
                anchored.extend(seen);
                return Support::Anchored;
            }
            if matches!(v, crate::world::Voxel::Solid(m) if is_bonding(m)) {
                seen.insert(q);
                stack.push(q);
            }
        }
    }
    let mut v: Vec<IVec3> = seen.into_iter().collect();
    v.sort_by_key(|p| (p.y, p.z, p.x));
    Support::Detached(v)
}

/// Set of cells as a bitset over their bounding box (a hash set when the box
/// would be huge): membership tests for big removals stay cheap.
enum CellBits {
    Bits { lo: IVec3, size: IVec3, bits: Vec<u64> },
    Hash(HashSet<IVec3>),
}

impl CellBits {
    fn new(cells: &[IVec3]) -> Self {
        let lo = cells.iter().fold(IVec3::MAX, |a, &c| a.min(c));
        let hi = cells.iter().fold(IVec3::MIN, |a, &c| a.max(c));
        let size = (hi - lo + IVec3::ONE).max(IVec3::ONE);
        let n = size.x as u64 * size.y as u64 * size.z as u64;
        if cells.is_empty() || n > 1 << 28 {
            return CellBits::Hash(cells.iter().copied().collect());
        }
        let mut bits = vec![0u64; n.div_ceil(64) as usize];
        for &c in cells {
            let d = c - lo;
            let i = d.x as usize + size.x as usize * (d.y as usize + size.y as usize * d.z as usize);
            bits[i >> 6] |= 1 << (i & 63);
        }
        CellBits::Bits { lo, size, bits }
    }

    #[inline]
    fn contains(&self, c: &IVec3) -> bool {
        match self {
            CellBits::Hash(h) => h.contains(c),
            CellBits::Bits { lo, size, bits } => {
                let d = *c - *lo;
                if d.cmplt(IVec3::ZERO).any() || d.cmpge(*size).any() {
                    return false;
                }
                let i = d.x as usize + size.x as usize * (d.y as usize + size.y as usize * d.z as usize);
                bits[i >> 6] >> (i & 63) & 1 != 0
            }
        }
    }
}

/// After cells were removed, find components that lost their support.
/// `removed` are the cells that became non-solid.
pub fn detached_after_removal(world: &World, removed: &[IVec3], anchor_y: i32, budget: usize, budget_hits: &mut u64) -> Vec<Vec<IVec3>> {
    let mut out: Vec<Vec<IVec3>> = vec![];
    let mut claimed: HashSet<IVec3> = HashSet::default();
    let mut anchored: HashSet<IVec3> = HashSet::default();
    let mut memo = ColumnMemo::default();
    // interior cells of a big removal only border other removed cells
    let gone = CellBits::new(removed);
    for &r in removed {
        for d in NEIGH {
            let s = r + d;
            if gone.contains(&s) || claimed.contains(&s) || anchored.contains(&s) || !is_bonding(world.material(s)) {
                continue;
            }
            match component_cached(world, s, anchor_y, budget, &mut anchored, &mut memo) {
                Support::Detached(cells) => {
                    claimed.extend(cells.iter().copied());
                    if !cells.is_empty() {
                        out.push(cells);
                    }
                }
                Support::BudgetExceeded => *budget_hits += 1,
                Support::Anchored => {}
            }
        }
    }
    out
}

/// Components containing any of `seeds` (e.g. freshly placed cells) that have no support.
pub fn detached_from_seeds(world: &World, seeds: &[IVec3], anchor_y: i32, budget: usize, budget_hits: &mut u64) -> Vec<Vec<IVec3>> {
    let mut out = vec![];
    let mut claimed: HashSet<IVec3> = HashSet::default();
    let mut anchored: HashSet<IVec3> = HashSet::default();
    let mut memo = ColumnMemo::default();
    for &s in seeds {
        if claimed.contains(&s) || anchored.contains(&s) || !is_bonding(world.material(s)) {
            continue;
        }
        match component_cached(world, s, anchor_y, budget, &mut anchored, &mut memo) {
            Support::Detached(cells) => {
                claimed.extend(cells.iter().copied());
                if !cells.is_empty() {
                    out.push(cells);
                }
            }
            Support::BudgetExceeded => *budget_hits += 1,
            Support::Anchored => {}
        }
    }
    out
}

/// One component walk in progress: the stack, the cells seen and, in the
/// order seen, each cell with its material.
struct Walk {
    stack: Vec<IVec3>,
    seen: HashSet<IVec3>,
    cells: Vec<(IVec3, MaterialId)>,
}

/// (y, z, x) order as one integer key.
fn yzx_key(p: IVec3) -> u64 {
    const O: i64 = 1 << 20;
    (((p.y as i64 + O) as u64) << 42) | (((p.z as i64 + O) as u64) << 21) | ((p.x as i64 + O) as u64)
}

/// A support search that stops after any number of work units and resumes
/// on a later tick (P05): one pop of the walk, or one seed, is one unit. It
/// walks the cells next to removed cells first, then (with support on
/// placement) the placed cells, exactly like [`detached_after_removal`] and
/// [`detached_from_seeds`]; the parts it proves detached are published
/// together when it is done. It keeps a box of every cell it read, so a solid
/// change elsewhere does not make it start over.
pub struct SupportJob {
    /// Seeds next to removed cells, and placed cells (support on placement).
    pub removal: Vec<IVec3>,
    pub placed: Vec<IVec3>,
    /// Work units since the job (re)started: re-running this many units on
    /// the same world rebuilds the job's state (checkpoints).
    pub units: u64,
    budget: usize,
    phase: usize,
    next: usize,
    walk: Option<Walk>,
    claimed: HashSet<IVec3>,
    anchored: HashSet<IVec3>,
    memo: ColumnMemo,
    found: [Vec<Vec<(IVec3, MaterialId)>>; 2],
    lo: IVec3,
    hi: IVec3,
    pub budget_hits: u64,
}

impl SupportJob {
    /// A job for the cells that became non-solid (`removed`) and, if given,
    /// the cells that became solid.
    pub fn new(removed: &[IVec3], placed: Vec<IVec3>, budget: usize) -> Self {
        let gone = CellBits::new(removed);
        let mut seeds = vec![];
        for &r in removed {
            for d in NEIGH {
                let s = r + d;
                if !gone.contains(&s) {
                    seeds.push(s);
                }
            }
        }
        Self::from_seeds(seeds, placed, budget)
    }

    /// A job from seed lists as saved in a checkpoint.
    pub fn from_seeds(removal: Vec<IVec3>, placed: Vec<IVec3>, budget: usize) -> Self {
        Self {
            removal,
            placed,
            units: 0,
            budget,
            phase: 0,
            next: 0,
            walk: None,
            claimed: HashSet::default(),
            anchored: HashSet::default(),
            memo: ColumnMemo::default(),
            found: [vec![], vec![]],
            lo: IVec3::MAX,
            hi: IVec3::MIN,
            budget_hits: 0,
        }
    }

    /// Forget all progress (a solid cell it depends on changed).
    pub fn restart(&mut self) {
        let (removal, placed) = (std::mem::take(&mut self.removal), std::mem::take(&mut self.placed));
        *self = Self::from_seeds(removal, placed, self.budget);
    }

    pub fn done(&self) -> bool {
        self.phase >= 2
    }

    /// Could a change at `c` alter this job's outcome?
    pub fn reads(&self, c: IVec3) -> bool {
        c.cmpge(self.lo - IVec3::ONE).all() && c.cmple(self.hi + IVec3::ONE).all()
    }

    /// Box of the cells read so far (min, max); empty before any read.
    pub fn read_box(&self) -> (IVec3, IVec3) {
        (self.lo - IVec3::ONE, self.hi + IVec3::ONE)
    }

    fn touch(&mut self, p: IVec3) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
    }

    /// The parts found, each cell with its material (sorted by y, z, x):
    /// removal parts, then placement parts that do not overlap them.
    pub fn take_parts(&mut self) -> Vec<Vec<(IVec3, MaterialId)>> {
        let mut parts = std::mem::take(&mut self.found[0]);
        let placed = std::mem::take(&mut self.found[1]);
        if !placed.is_empty() {
            let taken: HashSet<IVec3> = parts.iter().flatten().map(|c| c.0).collect();
            parts.extend(placed.into_iter().filter(|part| !part.iter().any(|c| taken.contains(&c.0))));
        }
        parts
    }

    /// Do up to `units` units of work; returns the units used. A seed that
    /// is skipped (not solid, or already decided) costs nothing: the edge of
    /// a big brush has many of them and they are cheap.
    pub fn run(&mut self, world: &World, anchor_y: i32, units: u64) -> u64 {
        let mut used = 0;
        while used < units && !self.done() {
            used += if self.walk.is_none() { self.next_seed(world, anchor_y) } else { self.walk_step(world, anchor_y) };
        }
        self.units += used;
        used
    }

    /// Start the walk from the next seed (or finish the phase); returns the
    /// units it cost.
    fn next_seed(&mut self, world: &World, anchor_y: i32) -> u64 {
        let seeds = if self.phase == 0 { &self.removal } else { &self.placed };
        let Some(&s) = seeds.get(self.next) else {
            // the placement pass starts from fresh caches, like detached_from_seeds
            self.phase += 1;
            self.next = 0;
            self.claimed = HashSet::default();
            self.anchored = HashSet::default();
            self.memo = ColumnMemo::default();
            return 0;
        };
        self.next += 1;
        self.touch(s);
        let m = world.material(s);
        if self.claimed.contains(&s) || self.anchored.contains(&s) || !is_bonding(m) {
            return 0;
        }
        let mut low = s.y;
        let up = s.y <= anchor_y || column_anchored_low(world, s, anchor_y, &mut self.memo, &mut low);
        self.touch(IVec3::new(s.x, low, s.z));
        if up {
            self.anchored.insert(s);
            return 1;
        }
        let mut seen = HashSet::default();
        seen.insert(s);
        self.walk = Some(Walk { stack: vec![s], seen, cells: vec![(s, m)] });
        1
    }

    /// One pop of the walk, as in [`component_cached`] (one unit).
    fn walk_step(&mut self, world: &World, anchor_y: i32) -> u64 {
        self.walk_pop(world, anchor_y);
        1
    }

    fn walk_pop(&mut self, world: &World, anchor_y: i32) {
        let Walk { mut stack, mut seen, mut cells } = self.walk.take().unwrap();
        let Some(p) = stack.pop() else {
            cells.sort_unstable_by_key(|c| yzx_key(c.0));
            self.claimed.extend(seen);
            self.found[self.phase].push(cells);
            return;
        };
        self.touch(p);
        let mut low = p.y;
        let up = p.y <= anchor_y || column_anchored_low(world, p, anchor_y, &mut self.memo, &mut low);
        self.touch(IVec3::new(p.x, low, p.z));
        if up {
            self.anchored.extend(seen);
            return;
        }
        if seen.len() > self.budget {
            self.anchored.extend(seen);
            self.budget_hits += 1;
            return;
        }
        for d in NEIGH.iter().rev() {
            let q = p + *d;
            if seen.contains(&q) {
                continue;
            }
            let v = world.get(q);
            if v == crate::world::Voxel::Unloaded || self.anchored.contains(&q) {
                self.anchored.extend(seen);
                return;
            }
            if let crate::world::Voxel::Solid(m) = v {
                if is_bonding(m) {
                    seen.insert(q);
                    stack.push(q);
                    cells.push((q, m));
                }
            }
        }
        self.walk = Some(Walk { stack, seen, cells });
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

    /// P07-T01: two-support beam: cut one → fixed; cut both → one moving component.
    #[test]
    fn two_anchor_beam() {
        let mut w = world();
        // posts at x=10 and x=40, beam across at y=20
        w.apply_edit(2, EditShape::Box { min: IVec3::new(10, 4, 10), max: IVec3::new(12, 20, 12) }, LOG);
        w.apply_edit(3, EditShape::Box { min: IVec3::new(40, 4, 10), max: IVec3::new(42, 20, 12) }, LOG);
        w.apply_edit(4, EditShape::Box { min: IVec3::new(8, 20, 10), max: IVec3::new(44, 22, 12) }, PLANKS);
        let (_, cs) = w.apply_edit(5, EditShape::Box { min: IVec3::new(10, 8, 10), max: IVec3::new(12, 9, 12) }, AIR);
        let removed: Vec<IVec3> = cs.cells.iter().map(|c| c.0).collect();
        assert!(detached_after_removal(&w, &removed, 0, 100_000, &mut 0).is_empty());
        let (_, cs) = w.apply_edit(6, EditShape::Box { min: IVec3::new(40, 8, 10), max: IVec3::new(42, 9, 12) }, AIR);
        let removed: Vec<IVec3> = cs.cells.iter().map(|c| c.0).collect();
        let parts = detached_after_removal(&w, &removed, 0, 100_000, &mut 0);
        assert_eq!(parts.len(), 1, "beam + upper post stubs form one component");
        // beam 36*2*2 + two post stubs 2*2*11
        assert_eq!(parts[0].len(), 36 * 2 * 2 + 2 * (2 * 2 * 11));
    }

    /// Corner-only contact is not a bond.
    #[test]
    fn corner_contact_is_not_support() {
        let mut w = world();
        w.apply_edit(2, EditShape::Box { min: IVec3::new(20, 4, 20), max: IVec3::new(22, 10, 22) }, STONE);
        // a cube touching the pillar's top only along an edge/corner
        w.apply_edit(3, EditShape::Box { min: IVec3::new(22, 10, 22), max: IVec3::new(25, 13, 25) }, crate::material::ids::BRICK);
        match component(&w, IVec3::new(23, 11, 23), 0, 10_000) {
            Support::Detached(c) => assert_eq!(c.len(), 27),
            other => panic!("expected detached, got {other:?}"),
        }
    }
}
