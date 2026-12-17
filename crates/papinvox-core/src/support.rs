//! Support / detachment and a temporary kinematic fall.
//!
//! * Face-sharing solid cells are connected; edge/corner contact is not a bond.
//! * Anchors: the world floor (y == `anchor_y`) and any unloaded neighbour
//!   (unknown support ⇒ keep the part fixed, per the plan).
//! * Search is a depth-first walk that tries "down" first, so a supported
//!   cell usually proves support in ~height steps instead of flooding terrain.
//! * Detached parts become rigid bodies: see [`crate::body`] and [`crate::physics`].

pub use crate::fasthash::CellHasher;
use crate::material::{blocks_ray, is_foliage};
use crate::world::{Brick, MaterialId, Voxel, World, BRICK};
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
    /// Brick columns: from a uniform solid brick (key: its brick coordinates)
    /// the walk steps down through uniform solid bricks to this brick y.
    /// Valid only while the world does not change (cleared every run).
    bricks: crate::fasthash::FastMap<(i32, i32, i32), i32>,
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
                if !carries(*m) {
                    return fail(memo, y);
                }
                // step down the uniform solid bricks below as the loop would,
                // stopping where it would do anything else; remember how far
                let entry = (gb.x, gb.y, gb.z);
                let bottom = match memo.bricks.get(&entry) {
                    Some(&b) => b,
                    None => {
                        let mut g = gb.y;
                        loop {
                            let next = g * BRICK - 1;
                            if next <= anchor_y || in_solid(memo, next).is_some() {
                                break;
                            }
                            match world.brick(IVec3::new(gb.x, g - 1, gb.z)) {
                                Some(Brick::Uniform(m)) if carries(*m) => g -= 1,
                                _ => break,
                            }
                        }
                        memo.bricks.insert(entry, g);
                        g
                    }
                };
                y = bottom * BRICK - 1;
            }
            Some(b) => {
                let l = q - gb * BRICK;
                if !carries(b.get((l.x + l.y * BRICK + l.z * BRICK * BRICK) as usize)) {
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

/// Does `m` hold anything up? Every solid but foliage: leaves, flowers and
/// reeds hang on the wood or ground they touch, but a crown leaning on a
/// neighbour's crown or on a slope does not keep a cut tree standing.
#[inline]
pub fn carries(m: MaterialId) -> bool {
    blocks_ray(m) && !is_foliage(m)
}

/// Cells the plain walks ([`component`], [`detached_after_removal`]) join:
/// those that carry (they leave foliage alone; [`SupportJob`] shares it out).
pub fn is_bonding(m: MaterialId) -> bool {
    carries(m)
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
            if v == Voxel::Unloaded || anchored.contains(&q) {
                anchored.extend(seen);
                return Support::Anchored;
            }
            if matches!(v, Voxel::Solid(m) if is_bonding(m)) {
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

/// Removed cells as runs along +x (start, length), in the order they are
/// listed: an edit lists whole rows, so a big dig is a few runs per row.
pub fn removal_runs(cells: impl IntoIterator<Item = IVec3>) -> Vec<(IVec3, u32)> {
    merge_runs(cells.into_iter().map(|c| (c, 1)))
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

/// The cells next to a removal (given as [`removal_runs`]) that were not
/// removed themselves, in the order the removal lists them (each removed
/// cell's neighbors in `NEIGH` order), each once: the later copies of a
/// seed are always skipped by the search, so dropping them changes nothing.
///
/// For a dense removal the work is done on bit rows over the padded bounding
/// box, 64 cells at a time: the seed set is the removal grown by one cell
/// minus the removal, and only removed cells next to a seed (the shell) are
/// visited one by one.
pub fn removal_seeds(runs: &[(IVec3, u32)]) -> Vec<IVec3> {
    if runs.is_empty() {
        return vec![];
    }
    let (lo, hi) = runs.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), &(c, n)| (a.min(c), b.max(c + IVec3::new(n as i32 - 1, 0, 0))));
    let (lo, hi) = (lo - IVec3::ONE, hi + IVec3::ONE);
    let size = hi - lo + IVec3::ONE;
    let w = (size.x as usize).div_ceil(64);
    let rows = size.y as usize * size.z as usize;
    if (w * rows) as u64 > 1 << 21 {
        // sparse over a huge box: one hash lookup per neighbor
        let cells = || runs.iter().flat_map(|&(c, n)| (0..n as i32).map(move |k| c + IVec3::new(k, 0, 0)));
        let gone: HashSet<IVec3> = cells().collect();
        let mut out = vec![];
        let mut emitted: HashSet<IVec3> = HashSet::default();
        for r in cells() {
            for d in NEIGH {
                let s = r + d;
                if !gone.contains(&s) && emitted.insert(s) {
                    out.push(s);
                }
            }
        }
        return out;
    }
    let (sy, sz) = (size.y as usize, size.z as usize);
    let at = |c: IVec3| {
        let d = c - lo;
        ((d.z as usize * sy + d.y as usize) * w + (d.x as usize >> 6), d.x as u32 & 63)
    };
    let mut gone = vec![0u64; w * rows];
    for &(c, n) in runs {
        let (i, b) = at(c);
        for (i, m) in row_words(i, b, n as usize) {
            gone[i] |= m;
        }
    }
    // rows shifted by one cell along x, carrying across words
    let shl = |v: &[u64], i: usize| v[i] << 1 | if !i.is_multiple_of(w) { v[i - 1] >> 63 } else { 0 };
    let shr = |v: &[u64], i: usize| v[i] >> 1 | if i % w + 1 < w { v[i + 1] << 63 } else { 0 };
    let grow = |v: &[u64], i: usize| {
        let row = i / w;
        let (y, z) = (row % sy, row / sy);
        let mut g = shl(v, i) | shr(v, i);
        if y > 0 {
            g |= v[i - w];
        }
        if y + 1 < sy {
            g |= v[i + w];
        }
        if z > 0 {
            g |= v[i - w * sy];
        }
        if z + 1 < sz {
            g |= v[i + w * sy];
        }
        g
    };
    let mut seed: Vec<u64> = (0..gone.len()).map(|i| grow(&gone, i) & !gone[i]).collect();
    let shell: Vec<u64> = (0..gone.len()).map(|i| grow(&seed, i) & gone[i]).collect();
    let mut out = vec![];
    for &(c, n) in runs {
        let (i0, b0) = at(c);
        for (i, m) in row_words(i0, b0, n as usize) {
            // the shell cells of this run, in +x order
            let mut bits = shell[i] & m;
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let r = IVec3::new(lo.x + (i % w) as i32 * 64 + bit as i32, c.y, c.z);
                for d in NEIGH {
                    let s = r + d;
                    let (j, sb) = at(s);
                    if seed[j] >> sb & 1 != 0 {
                        seed[j] &= !(1 << sb);
                        out.push(s);
                    }
                }
            }
        }
    }
    out
}

/// The words and masks covering `len` bits of a row from word `i`, bit `b`.
fn row_words(mut i: usize, b: u32, len: usize) -> impl Iterator<Item = (usize, u64)> {
    let (mut b, mut left) = (b as usize, len);
    std::iter::from_fn(move || {
        if left == 0 {
            return None;
        }
        let n = left.min(64 - b);
        let mask = if n == 64 { !0 } else { ((1u64 << n) - 1) << b };
        let out = (i, mask);
        left -= n;
        i += 1;
        b = 0;
        Some(out)
    })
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

/// How far leaves go with a falling frame, through leaves, in cells: about
/// 2 m, the reach of the widest crowns around their twigs.
pub fn crown_reach() -> u32 {
    (20 * crate::res()) as u32
}

mod crown;
pub mod fell;
use crown::{Crown, CrownMask};

/// A set of cells as 512-bit masks of 8³ bricks: the walks test a cell's
/// neighbours, which share its brick, and a few thousand bricks stay in
/// cache where a hash set of the same hundreds of thousands of cells
/// does not.
#[derive(Default, Clone)]
pub(crate) struct CellSet {
    bricks: crate::fasthash::FastMap<IVec3, [u64; 8]>,
    len: usize,
}

impl CellSet {
    #[inline]
    fn at(c: IVec3) -> (IVec3, usize, u64) {
        let i = ((c.x & 7) | (c.y & 7) << 3 | (c.z & 7) << 6) as usize;
        (c >> 3, i >> 6, 1u64 << (i & 63))
    }

    #[inline]
    pub(crate) fn contains(&self, c: &IVec3) -> bool {
        let (k, w, b) = Self::at(*c);
        self.bricks.get(&k).is_some_and(|m| m[w] & b != 0)
    }

    /// True when `c` was not in the set.
    #[inline]
    pub(crate) fn insert(&mut self, c: IVec3) -> bool {
        let (k, w, b) = Self::at(c);
        let m = self.bricks.entry(k).or_insert([0; 8]);
        let new = m[w] & b == 0;
        m[w] |= b;
        self.len += new as usize;
        new
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn clear(&mut self) {
        self.bricks.clear();
        self.len = 0;
    }

    /// Add every cell of `other`.
    pub(crate) fn union(&mut self, other: CellSet) {
        if self.len == 0 {
            *self = other;
            return;
        }
        for (k, o) in other.bricks {
            let m = self.bricks.entry(k).or_insert([0; 8]);
            for w in 0..8 {
                self.len += (o[w] & !m[w]).count_ones() as usize;
                m[w] |= o[w];
            }
        }
    }
}

/// Cells of the parts proven detached so far (about to leave the world):
/// frames and loose foliage as cells, crowns as the grids that shared them out.
#[derive(Default)]
struct Claimed {
    cells: CellSet,
    crowns: Vec<CrownMask>,
}

impl Claimed {
    #[inline]
    fn contains(&self, c: &IVec3) -> bool {
        self.cells.contains(c) || self.crowns.iter().any(|g| g.contains(*c))
    }
}

/// A walk in progress.
enum Walk {
    /// Cells that carry support, from a seed that carries, with the
    /// foliage they touch (in the order seen).
    Frame(FrameWalk),
    Crown(Box<Crown>),
    /// One side of a cut trunk against what it still touches.
    Bond(Box<fell::Bond>),
    /// Foliage from a foliage seed: held if it reaches a cell that carries.
    Loose {
        stack: Vec<IVec3>,
        seen: CellSet,
        cells: Vec<(IVec3, MaterialId)>,
    },
}

#[derive(Default)]
struct FrameWalk {
    stack: Vec<(IVec3, i32)>,
    seen: CellSet,
    cells: Vec<(IVec3, MaterialId)>,
    leaves: Vec<IVec3>,
    leaf_seen: CellSet,
}

impl FrameWalk {
    /// Claim a whole connected run in one brick row. Runs are disjoint:
    /// every cell of a previously discovered run is already marked.
    fn push(&mut self, world: &World, p: IVec3) -> (IVec3, IVec3) {
        let brick = world.brick(p >> 3).expect("loaded structural cell");
        let x = p.x & 7;
        let row = ((p.y & 7) * 8 + (p.z & 7) * 64) as usize;
        let material = |i: i32| brick.get(row + i as usize);
        let mut a = x;
        let mut b = x;
        // The 10 cm simulation keeps its single-cell work units and replay
        // timing. Fine grids discover adjacent cells within the same brick.
        if crate::res() > 1 {
            while a > 0 && carries(material(a - 1)) {
                a -= 1;
            }
            while b < 7 && carries(material(b + 1)) {
                b += 1;
            }
        }
        let start = p - IVec3::X * (x - a);
        for i in a..=b {
            let c = start + IVec3::X * (i - a);
            self.seen.insert(c);
            self.cells.push((c, material(i)));
        }
        self.stack.push((start, b - a + 1));
        (start, start + IVec3::X * (b - a))
    }
}

/// A support search that stops after any number of work units and resumes
/// on a later tick: one pop of a walk, or one seed, is one unit. It
/// walks from the cells next to removed cells first, then (with support on
/// placement) from the placed cells; the parts it proves detached are
/// published together when it is done. It keeps a box of every cell it read,
/// so a solid change elsewhere does not make it start over.
///
/// Only cells that [`carry`](carries) hold anything up. A detached frame
/// (wood, stone, planks) takes along the leaves nearer to it than to
/// anything else, and leaves left with nothing that carries fall on their own.
pub struct SupportJob {
    /// Seeds next to removed cells, and placed cells (support on placement).
    pub removal: Vec<IVec3>,
    pub placed: Vec<IVec3>,
    /// The trunk this job's cut went through, if it did (rule 6).
    pub felled: Option<fell::Felled>,
    /// Sides of that cut weighed so far.
    weighed: usize,
    /// Work units since the job (re)started: re-running this many units on
    /// the same world rebuilds the job's state (checkpoints).
    pub units: u64,
    budget: usize,
    phase: usize,
    next: usize,
    /// Seeds found on the way (leaves beyond a crown's reach), after the
    /// phase's own seeds.
    extra: Vec<IVec3>,
    walk: Option<Walk>,
    claimed: Claimed,
    anchored: CellSet,
    /// Foliage proven to hang on something that carries (since the last claim).
    leaf_held: CellSet,
    memo: ColumnMemo,
    found: [Vec<Vec<(IVec3, MaterialId)>>; 2],
    lo: IVec3,
    hi: IVec3,
    pub budget_hits: u64,
}

impl SupportJob {
    /// A job for the cells that became non-solid (`removed`, as runs) and, if given,
    /// the cells that became solid.
    pub fn new(removed: &[(IVec3, u32)], placed: Vec<IVec3>, budget: usize) -> Self {
        Self::from_seeds(removal_seeds(removed), placed, budget)
    }

    /// A job from seed lists as saved in a checkpoint.
    pub fn from_seeds(removal: Vec<IVec3>, placed: Vec<IVec3>, budget: usize) -> Self {
        Self {
            removal,
            placed,
            felled: None,
            weighed: 0,
            units: 0,
            budget,
            phase: 0,
            next: 0,
            extra: vec![],
            walk: None,
            claimed: Claimed::default(),
            anchored: CellSet::default(),
            leaf_held: CellSet::default(),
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
        let felled = self.felled.take();
        *self = Self { felled, ..Self::from_seeds(removal, placed, self.budget) };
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

    /// The parts found, each cell with its material (in walk order):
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
        // the world may have changed since the last run
        self.memo.bricks.clear();
        let mut used = 0;
        while used < units && !self.done() {
            used += if self.walk.is_none() { self.next_seed(world, anchor_y) } else { self.walk_step(world, anchor_y) };
        }
        self.units += used;
        used
    }

    /// Take the steps that cost nothing (seeds already decided, the ends of
    /// the passes) up to the next one that costs a unit. `run(units)` stops as
    /// soon as `units` are used, so a search re-run from a checkpoint can
    /// stop just short of `done` where the live one went on to it for free.
    pub fn run_free(&mut self, world: &World, anchor_y: i32) {
        while !self.done() && self.walk.is_none() && self.free_seed_ahead(world) {
            self.next_seed(world, anchor_y);
        }
    }

    /// Would the next seed cost nothing?
    fn free_seed_ahead(&self, world: &World) -> bool {
        let seeds = if self.phase == 0 { &self.removal } else { &self.placed };
        let Some(&s) = seeds.get(self.next).or_else(|| self.extra.get(self.next - seeds.len())) else {
            // the end of a phase, unless a cut trunk has still to be weighed
            return !self.bond_ahead();
        };
        let m = world.material(s);
        self.claimed.contains(&s) || if is_foliage(m) { self.leaf_held.contains(&s) } else { self.anchored.contains(&s) || !carries(m) }
    }

    /// Is there a side of a cut trunk left to weigh? None is once a side
    /// came loose.
    fn bond_ahead(&self) -> bool {
        self.phase == 0 && self.felled.as_ref().is_some_and(|f| self.weighed < f.sides.len() && !f.sides.iter().flatten().any(|c| self.claimed.contains(c)))
    }

    /// A part is proven detached: claim its cells. Foliage proven held so
    /// far may have hung on it.
    fn publish(&mut self, cells: Vec<(IVec3, MaterialId)>, seen: CellSet, crown: Option<CrownMask>) {
        self.claimed.cells.union(seen);
        self.claimed.crowns.extend(crown);
        self.found[self.phase].push(cells);
        self.leaf_held.clear();
    }

    /// Start the walk from the next seed (or finish the phase); returns the
    /// units it cost.
    fn next_seed(&mut self, world: &World, anchor_y: i32) -> u64 {
        let seeds = if self.phase == 0 { &self.removal } else { &self.placed };
        let s = match seeds.get(self.next) {
            Some(&s) => s,
            None => match self.extra.get(self.next - seeds.len()) {
                Some(&s) => s,
                None if self.bond_ahead() => {
                    let felled = self.felled.as_ref().unwrap();
                    let bond = fell::Bond::new(world, &felled.sides[self.weighed], felled.over(self.weighed));
                    self.weighed += 1;
                    self.walk = Some(Walk::Bond(Box::new(bond)));
                    return 1;
                }
                None => {
                    // the placement pass starts from fresh caches
                    self.phase += 1;
                    self.next = 0;
                    self.extra = vec![];
                    self.claimed = Claimed::default();
                    self.anchored = CellSet::default();
                    self.leaf_held = CellSet::default();
                    self.memo = ColumnMemo::default();
                    return 0;
                }
            },
        };
        self.next += 1;
        self.touch(s);
        let m = world.material(s);
        if self.claimed.contains(&s) {
            return 0;
        }
        if is_foliage(m) {
            if self.leaf_held.contains(&s) {
                return 0;
            }
            let mut seen = CellSet::default();
            seen.insert(s);
            self.walk = Some(Walk::Loose { stack: vec![s], seen, cells: vec![(s, m)] });
            return 1;
        }
        if self.anchored.contains(&s) || !carries(m) {
            return 0;
        }
        let mut low = s.y;
        let up = s.y <= anchor_y || column_anchored_low(world, s, anchor_y, &mut self.memo, &mut low);
        self.touch(IVec3::new(s.x, low, s.z));
        if up {
            self.anchored.insert(s);
            return 1;
        }
        let mut walk = FrameWalk::default();
        let (lo, hi) = walk.push(world, s);
        self.touch(lo);
        self.touch(hi);
        self.walk = Some(Walk::Frame(walk));
        1
    }

    /// One pop of the walk (one unit), or a bigger step of it and its units.
    fn walk_step(&mut self, world: &World, anchor_y: i32) -> u64 {
        match self.walk.take().unwrap() {
            Walk::Frame(walk) => self.frame_pop(world, anchor_y, walk),
            Walk::Loose { stack, seen, cells } => self.loose_pop(world, stack, seen, cells),
            Walk::Bond(mut bond) => {
                let verdict = bond.step(world, anchor_y, &mut self.memo);
                if bond.lo.x <= bond.hi.x {
                    self.touch(bond.lo);
                    self.touch(bond.hi);
                }
                match verdict {
                    fell::Verdict::Working(units) => {
                        self.walk = Some(Walk::Bond(bond));
                        return units;
                    }
                    fell::Verdict::Held => {}
                    fell::Verdict::Loose(cells, seen, leaves) => {
                        self.walk = Some(Walk::Crown(Box::new(Crown::new(cells, seen, leaves, self.lo, self.hi))));
                    }
                }
            }
            Walk::Crown(mut crown) => {
                if crown.step(world, &self.claimed) {
                    let (cells, frame, mask, frontier) = crown.finish();
                    self.publish(cells, frame, Some(mask));
                    self.extra.extend(frontier);
                } else {
                    self.touch(crown.lo);
                    self.touch(crown.hi);
                    self.walk = Some(Walk::Crown(crown));
                }
            }
        }
        1
    }

    /// The walk of [`component_cached`] over cells that carry, noting the
    /// foliage it touches.
    fn frame_pop(&mut self, world: &World, anchor_y: i32, mut walk: FrameWalk) {
        let Some((p, len)) = walk.stack.pop() else {
            self.walk = Some(Walk::Crown(Box::new(Crown::new(walk.cells, walk.seen, walk.leaves, self.lo, self.hi))));
            return;
        };
        let mut low = p.y;
        let up = p.y <= anchor_y || column_anchored_low(world, p, anchor_y, &mut self.memo, &mut low);
        self.touch(IVec3::new(p.x, low, p.z));
        if up || walk.seen.len() > self.budget {
            self.budget_hits += u64::from(!up);
            self.anchored.union(walk.seen);
            return;
        }
        for d in NEIGH.iter().rev() {
            let (from, end) = if d.x > 0 {
                (len - 1, len)
            } else if d.x < 0 {
                (0, 1)
            } else {
                (0, len)
            };
            // a run lies in one brick row, so its neighbours in one
            // direction do too: one brick lookup for them all
            let brick = world.brick((p + IVec3::X * from + *d) >> 3);
            for x in from..end {
                let q = p + IVec3::X * x + *d;
                if walk.seen.contains(&q) {
                    continue;
                }
                let v = match brick {
                    None => Voxel::Unloaded,
                    Some(b) => match b.get(crate::world::cell_index_in_brick(q)) {
                        crate::world::AIR => Voxel::Air,
                        m => Voxel::Solid(m),
                    },
                };
                if v == Voxel::Unloaded || self.anchored.contains(&q) {
                    self.anchored.union(walk.seen);
                    return;
                }
                if let Voxel::Solid(m) = v {
                    if carries(m) {
                        let (lo, hi) = walk.push(world, q);
                        self.touch(lo);
                        self.touch(hi);
                    } else if is_foliage(m) && walk.leaf_seen.insert(q) {
                        walk.leaves.push(q);
                    }
                }
            }
        }
        self.walk = Some(Walk::Frame(walk));
    }

    /// Foliage walk: held as soon as it reaches a cell that carries (or
    /// foliage already proven held); cells of parts already claimed are gone.
    fn loose_pop(&mut self, world: &World, mut stack: Vec<IVec3>, mut seen: CellSet, mut cells: Vec<(IVec3, MaterialId)>) {
        let Some(p) = stack.pop() else {
            self.publish(cells, seen, None);
            return;
        };
        self.touch(p);
        if seen.len() > self.budget {
            self.leaf_held.union(seen);
            self.budget_hits += 1;
            return;
        }
        for d in NEIGH.iter().rev() {
            let q = p + *d;
            if seen.contains(&q) || self.claimed.contains(&q) {
                continue;
            }
            match world.get(q) {
                Voxel::Unloaded => {
                    self.leaf_held.union(seen);
                    return;
                }
                Voxel::Solid(m) if carries(m) || (is_foliage(m) && self.leaf_held.contains(&q)) => {
                    self.leaf_held.union(seen);
                    return;
                }
                Voxel::Solid(m) if is_foliage(m) => {
                    seen.insert(q);
                    stack.push(q);
                    cells.push((q, m));
                }
                _ => {}
            }
        }
        self.walk = Some(Walk::Loose { stack, seen, cells });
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

    /// Two-support beam: cut one → fixed; cut both → one moving component.
    #[test]
    fn two_anchor_beam() {
        let mut w = world();
        // posts at x=10 and x=40, beam across at y=20
        w.apply_edit(2, EditShape::Box { min: IVec3::new(10, 4, 10), max: IVec3::new(12, 20, 12) }, LOG);
        w.apply_edit(3, EditShape::Box { min: IVec3::new(40, 4, 10), max: IVec3::new(42, 20, 12) }, LOG);
        w.apply_edit(4, EditShape::Box { min: IVec3::new(8, 20, 10), max: IVec3::new(44, 22, 12) }, PLANKS);
        let (_, cs) = w.apply_edit(5, EditShape::Box { min: IVec3::new(10, 8, 10), max: IVec3::new(12, 9, 12) }, AIR);
        let removed: Vec<IVec3> = cs.cells().map(|c| c.0).collect();
        assert!(detached_after_removal(&w, &removed, 0, 100_000, &mut 0).is_empty());
        let (_, cs) = w.apply_edit(6, EditShape::Box { min: IVec3::new(40, 8, 10), max: IVec3::new(42, 9, 12) }, AIR);
        let removed: Vec<IVec3> = cs.cells().map(|c| c.0).collect();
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

    /// Leaves hold nothing up: a tree whose crown leans on its neighbour's
    /// crown and on a curtain of leaves down to the ground still falls when
    /// its trunk is cut. It takes the leaves nearer to it than to anything
    /// else (its whole crown, none of the neighbour's, the top of the
    /// curtain), and no foliage is left hanging on nothing.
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
        let removed = merge_runs(cs.runs.iter().map(|r| (r.start, r.len)));
        let mut job = SupportJob::new(&removed, vec![], 100_000);
        while !job.done() {
            job.run(&w, 0, 1000);
        }
        let parts = job.take_parts();
        assert_eq!(parts.len(), 1, "the cut tree falls");
        let count = |m| parts[0].iter().filter(|c| c.1 == m).count();
        assert_eq!(count(LOG), 2 * 2 * 21, "the trunk above the cut");
        assert_eq!(count(LEAVES), 16 * 12 * 14 - 2 * 8 * 2, "its whole crown (less the trunk inside it)");
        assert_eq!(count(LEAVES_BIRCH), 0, "none of the neighbour's");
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
                        for d in NEIGH {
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

    /// The bit-row seed extraction gives the plain neighbor walk's seeds,
    /// first copies only, in the same order (dense, sparse, x rows wider
    /// than a word, and a huge sparse box).
    #[test]
    fn removal_seeds_match_neighbor_walk() {
        let mut rng = crate::rng::Rng::new(7);
        let mut cases: Vec<Vec<IVec3>> = vec![];
        for (n, span) in [(400, IVec3::new(9, 7, 8)), (3000, IVec3::new(150, 6, 5)), (60, IVec3::new(40, 40, 40))] {
            let mut cells: Vec<IVec3> =
                (0..n).map(|_| IVec3::new(rng.range_i32(-3, span.x - 3), rng.range_i32(5, span.y + 5), rng.range_i32(-70, span.z - 70))).collect();
            let mut seen = HashSet::default();
            cells.retain(|c| seen.insert(*c));
            cases.push(cells);
        }
        cases.push((0..20).map(|i| IVec3::new(i * 3, i * 2, 0)).collect());
        cases.push(vec![IVec3::new(0, 0, 0), IVec3::new(5000, 3000, 4000)]);
        cases.push(vec![IVec3::new(63, 1, 1), IVec3::new(64, 1, 1), IVec3::new(127, 1, 1), IVec3::new(128, 2, 1)]);
        for cells in &cases {
            let gone: HashSet<IVec3> = cells.iter().copied().collect();
            let mut want = vec![];
            let mut emitted = HashSet::default();
            for &r in cells {
                for d in NEIGH {
                    let s = r + d;
                    if !gone.contains(&s) && emitted.insert(s) {
                        want.push(s);
                    }
                }
            }
            assert_eq!(removal_seeds(&removal_runs(cells.iter().copied())), want);
        }
    }
}
