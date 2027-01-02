//! Sparse, editable voxel world.
//!
//! Layout: chunk = 32³ cells, brick = 8³ cells, 4³ = 64 bricks per chunk.
//! Empty and single-material bricks are stored as tags; mixed bricks use a
//! dense `u16` array. Air is material 0; an absent chunk is *unloaded*,
//! which is a distinct state from air.

use crate::material::{blocks_ray, WATERS};
use crate::packed::{Packed, PackedBrick};
use glam::{IVec3, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

pub type MaterialId = u16;
pub const AIR: MaterialId = 0;

pub const CHUNK: i32 = 32;
pub const BRICK: i32 = 8;
pub const BRICKS_PER_AXIS: i32 = CHUNK / BRICK; // 4
pub const BRICKS_PER_CHUNK: usize = 64;
pub const CELLS_PER_BRICK: usize = 512;

/// Global cell → (chunk coord, local cell in chunk) using Euclidean division,
/// so x = -1 is local cell 31 of chunk -1.
#[inline]
pub fn split_cell(p: IVec3) -> (IVec3, IVec3) {
    let c = IVec3::new(p.x.div_euclid(CHUNK), p.y.div_euclid(CHUNK), p.z.div_euclid(CHUNK));
    let l = IVec3::new(p.x.rem_euclid(CHUNK), p.y.rem_euclid(CHUNK), p.z.rem_euclid(CHUNK));
    (c, l)
}

#[inline]
pub fn join_cell(chunk: IVec3, local: IVec3) -> IVec3 {
    chunk * CHUNK + local
}

/// Global cell → global brick coordinate.
#[inline]
pub fn brick_of(p: IVec3) -> IVec3 {
    IVec3::new(p.x.div_euclid(BRICK), p.y.div_euclid(BRICK), p.z.div_euclid(BRICK))
}

#[inline]
pub(crate) fn brick_slot(local_cell: IVec3) -> usize {
    let b = local_cell / BRICK;
    (b.x + b.y * BRICKS_PER_AXIS + b.z * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize
}

/// Changed bricks come chunk by chunk, and then as the chunk has them.
#[inline]
pub(crate) fn brick_order(b: IVec3) -> impl Ord {
    let chunk = b.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
    let at = b - chunk * BRICKS_PER_AXIS;
    (chunk.x, chunk.y, chunk.z, at.x + BRICKS_PER_AXIS * (at.y + BRICKS_PER_AXIS * at.z))
}

#[inline]
pub fn cell_index_in_brick(local_cell: IVec3) -> usize {
    let c = IVec3::new(local_cell.x & 7, local_cell.y & 7, local_cell.z & 7);
    (c.x + c.y * BRICK + c.z * BRICK * BRICK) as usize
}

#[derive(Clone, Debug, PartialEq)]
pub enum Brick {
    Empty,
    Uniform(MaterialId),
    /// Dense, transient editing form. `compact()` turns it into `Packed`.
    Mixed(Box<[MaterialId; CELLS_PER_BRICK]>),
    /// Storage form: occupancy mask + palette + variable-width indices.
    Packed(PackedBrick),
}

impl Brick {
    #[inline]
    pub fn get(&self, i: usize) -> MaterialId {
        match self {
            Brick::Empty => AIR,
            Brick::Uniform(m) => *m,
            Brick::Mixed(d) => d[i],
            Brick::Packed(p) => p.get(i),
        }
    }

    /// Returns the old value. Expands to a dense brick only when needed.
    pub fn set(&mut self, i: usize, m: MaterialId) -> MaterialId {
        let old = self.get(i);
        if old == m {
            return old;
        }
        match self {
            Brick::Mixed(d) => d[i] = m,
            Brick::Packed(p) => {
                let mut d = p.unpack();
                d[i] = m;
                *self = Brick::Mixed(d);
            }
            _ => {
                let mut d = Box::new([old; CELLS_PER_BRICK]);
                d[i] = m;
                *self = Brick::Mixed(d);
            }
        }
        old
    }

    /// Set `n` cells from index `i` (one row) to `m`, calling `changed(k,
    /// old)` for each cell `i + k` that had another value. Expands to a
    /// dense brick only when a cell changes.
    pub fn fill(&mut self, i: usize, n: usize, m: MaterialId, mut changed: impl FnMut(usize, MaterialId)) {
        self.fill_runs(i, n, m, |start, len, old| {
            for k in start..start + len {
                changed(k, old);
            }
        });
    }

    /// The cells `of` it, and air for the others.
    pub(crate) fn cells_of(&self, of: &[u64; BRICK as usize]) -> [MaterialId; CELLS_PER_BRICK] {
        let mut out = match self {
            Brick::Empty => return [AIR; CELLS_PER_BRICK],
            Brick::Uniform(m) => [*m; CELLS_PER_BRICK],
            Brick::Mixed(d) => **d,
            Brick::Packed(p) => *p.unpack(),
        };
        crate::bits::keep(&mut out, of);
        out
    }

    /// Every cell, spread out to be written.
    pub(crate) fn cells_mut(&mut self) -> &mut [MaterialId; CELLS_PER_BRICK] {
        match self {
            Brick::Mixed(_) => {}
            Brick::Packed(p) => *self = Brick::Mixed(p.unpack()),
            _ => *self = Brick::Mixed(Box::new([self.get(0); CELLS_PER_BRICK])),
        }
        let Brick::Mixed(d) = self else { unreachable!() };
        d
    }

    fn fill_runs(&mut self, i: usize, n: usize, m: MaterialId, mut changed: impl FnMut(usize, usize, MaterialId)) {
        if !matches!(self, Brick::Mixed(_)) && (0..n).all(|k| self.get(i + k) == m) {
            return;
        }
        let d = self.cells_mut();
        let mut k = 0;
        for run in d[i..i + n].chunk_by_mut(|a, b| a == b) {
            if run[0] != m {
                changed(k, run.len(), run[0]);
                run.fill(m);
            }
            k += run.len();
        }
    }

    /// Re-encode a dense brick into its storage form (tag or packed).
    pub fn compact(&mut self) {
        if let Brick::Mixed(d) = self {
            *self = Brick::of(d);
        }
    }

    /// The compact brick of these cells.
    pub(crate) fn of(d: &[MaterialId; CELLS_PER_BRICK]) -> Self {
        match PackedBrick::pack(d) {
            Packed::Empty => Brick::Empty,
            Packed::Uniform(m) => Brick::Uniform(m),
            Packed::Mixed(p) => Brick::Packed(p),
        }
    }

    /// Ray-blocking cells as bits: one u64 per z slice, bit x + 8y. Packed
    /// bricks without water, standing or falling, read it straight off their
    /// occupancy mask.
    pub fn solid_bits(&self) -> [u64; BRICK as usize] {
        let all = |on: bool| [if on { u64::MAX } else { 0 }; BRICK as usize];
        match self {
            Brick::Empty => all(false),
            Brick::Uniform(m) => all(crate::material::blocks_ray(*m)),
            Brick::Packed(p) if !WATERS.iter().any(|&m| p.may_contain(m)) => p.mask(),
            _ => {
                let mut out = [0u64; BRICK as usize];
                for (i, bit) in (0..CELLS_PER_BRICK).map(|i| (i, crate::material::blocks_ray(self.get(i)))) {
                    out[i >> 6] |= (bit as u64) << (i & 63);
                }
                out
            }
        }
    }

    /// Cells whose material passes `test` (air never does), as in
    /// [`Self::solid_bits`].
    pub fn bits_where(&self, test: &dyn Fn(MaterialId) -> bool) -> [u64; BRICK as usize] {
        match self {
            Brick::Empty => [0; BRICK as usize],
            Brick::Uniform(m) => [if *m != AIR && test(*m) { u64::MAX } else { 0 }; BRICK as usize],
            Brick::Mixed(d) => crate::bits::of(d, test),
            Brick::Packed(p) => p.mask_where(test),
        }
    }

    /// Number of ray-blocking cells (not air, not water).
    pub fn solid_count(&self) -> u32 {
        match self {
            Brick::Empty => 0,
            Brick::Uniform(m) => {
                if crate::material::blocks_ray(*m) {
                    CELLS_PER_BRICK as u32
                } else {
                    0
                }
            }
            Brick::Mixed(d) => d.iter().filter(|&&m| crate::material::blocks_ray(m)).count() as u32,
            Brick::Packed(p) => PackedBrick::solid_count(&p.words),
        }
    }

    /// Holds more than one value (dense or packed).
    pub fn is_mixed(&self) -> bool {
        matches!(self, Brick::Mixed(_) | Brick::Packed(_))
    }

    pub fn heap_bytes(&self) -> usize {
        match self {
            Brick::Mixed(_) => CELLS_PER_BRICK * 2,
            Brick::Packed(p) => p.bytes(),
            _ => 0,
        }
    }
}

/// 64 bricks stored sparsely: a `fill` brick (empty or uniform) for most
/// slots, and only the bricks that differ from it, found by mask + popcount.
/// Most chunks of a fine-grained world are all air or nearly all stone.
#[derive(Clone, Debug)]
pub struct Chunk {
    mask: u64,
    list: Vec<Brick>, // one per set mask bit, in slot order
    fill: Brick,
    pub revision: u64,
}

impl Default for Chunk {
    fn default() -> Self {
        Self { mask: 0, list: Vec::new(), fill: Brick::Empty, revision: 0 }
    }
}

impl Chunk {
    /// The chunk to keep in a world. Chunks of one material (or air), as
    /// generated, are one and the same allocation, however many there are:
    /// a mountain is millions of chunks of plain rock.
    pub fn shared(self) -> Arc<Chunk> {
        // a few materials a thread, and no count that every thread writes
        thread_local! {
            static WHOLE: std::cell::RefCell<crate::fasthash::FastMap<MaterialId, Arc<Chunk>>> = Default::default();
        }
        let m = match self.fill {
            Brick::Empty => AIR,
            Brick::Uniform(m) if m != AIR => m,
            _ => return Arc::new(self),
        };
        if !self.is_collapsed() || self.revision != 0 {
            return Arc::new(self);
        }
        WHOLE.with_borrow_mut(|whole| whole.entry(m).or_insert_with(|| Arc::new(self)).clone())
    }

    /// The chunk with these bricks, by their slots in order.
    pub(crate) fn of(bricks: impl Iterator<Item = Brick>) -> Self {
        let mut chunk = Self::default();
        for (slot, brick) in bricks.enumerate().filter(|(_, b)| *b != Brick::Empty) {
            chunk.mask |= 1 << slot;
            chunk.list.push(brick);
        }
        chunk
    }

    /// A solid chunk stored as one fill brick.
    pub(crate) fn uniform(material: MaterialId) -> Self {
        Self { fill: Brick::Uniform(material), ..Default::default() }
    }

    /// Whether it is air all through, kept as one. (One that was dug empty
    /// is so only once it is compacted.)
    pub fn is_air(&self) -> bool {
        self.mask == 0 && self.fill == Brick::Empty
    }

    #[inline]
    pub fn get(&self, local: IVec3) -> MaterialId {
        self.brick(brick_slot(local)).get(cell_index_in_brick(local))
    }
    #[inline]
    pub fn set(&mut self, local: IVec3, m: MaterialId) -> MaterialId {
        let slot = brick_slot(local);
        if self.mask & (1 << slot) == 0 && self.fill.get(0) == m {
            return m;
        }
        self.brick_mut(slot).set(cell_index_in_brick(local), m)
    }

    /// Its layers of bricks, a bit each, that may have some of `m`.
    fn layers_of(&self, m: MaterialId) -> u8 {
        const LAYER: u64 = 0x000F_000F_000F_000F;
        let may = |b: &Brick| match b {
            Brick::Empty => m == AIR,
            Brick::Uniform(of) => *of == m,
            Brick::Packed(p) => p.may_contain(m),
            Brick::Mixed(d) => d.contains(&m),
        };
        let mut slots = if may(&self.fill) { !self.mask } else { 0 };
        let mut left = self.mask;
        for b in &self.list {
            let slot = left & left.wrapping_neg();
            left ^= slot;
            slots |= if may(b) { slot } else { 0 };
        }
        (0..4).fold(0, |all, y| all | u8::from(slots & LAYER << (4 * y) != 0) << y)
    }

    #[inline]
    fn rank(&self, slot: usize) -> usize {
        (self.mask & ((1u64 << slot) - 1)).count_ones() as usize
    }

    #[inline]
    pub fn brick(&self, slot: usize) -> &Brick {
        if self.mask & (1 << slot) != 0 {
            &self.list[self.rank(slot)]
        } else {
            &self.fill
        }
    }

    /// Mutable brick; stores a copy of the fill brick first if needed.
    pub fn brick_mut(&mut self, slot: usize) -> &mut Brick {
        let k = self.rank(slot);
        if self.mask & (1 << slot) == 0 {
            self.list.insert(k, self.fill.clone());
            self.mask |= 1 << slot;
        }
        &mut self.list[k]
    }

    /// All 64 bricks in slot order.
    pub fn bricks(&self) -> impl Iterator<Item = &Brick> + '_ {
        (0..BRICKS_PER_CHUNK).map(move |i| self.brick(i))
    }

    /// Every brick there is in some slot, each once (and the fill brick,
    /// which may be in none).
    pub(crate) fn kinds(&self) -> impl Iterator<Item = &Brick> + '_ {
        self.list.iter().chain(std::iter::once(&self.fill))
    }

    /// Every slot is the fill brick.
    pub fn is_collapsed(&self) -> bool {
        self.list.is_empty()
    }

    /// Bricks stored besides the fill brick.
    pub fn stored(&self) -> usize {
        self.list.len()
    }

    /// Compact one slot after a write; drop it if it became the fill brick.
    pub fn compact_slot(&mut self, slot: usize) {
        if self.mask & (1 << slot) != 0 {
            let k = self.rank(slot);
            self.list[k].compact();
            self.drop_fill(slot);
        }
    }

    /// Put a compact brick in a slot.
    fn put_brick(&mut self, slot: usize, brick: Brick) {
        *self.brick_mut(slot) = brick;
        self.drop_fill(slot);
    }

    /// A stored brick that is as the fill brick is not kept.
    fn drop_fill(&mut self, slot: usize) {
        let k = self.rank(slot);
        if self.list[k] == self.fill {
            self.list.remove(k);
            self.mask &= !(1 << slot);
        }
    }

    /// Compact every brick and re-pick the fill brick (the most common empty
    /// or uniform brick), storing only the others.
    pub fn compact(&mut self) {
        if self.is_collapsed() {
            self.list.shrink_to_fit();
            return;
        }
        // Most of a crown is air. With a strict majority of implicit
        // slots the current fill cannot change. Keep the sparse list,
        // without copying the packed payload of a single leaf.
        for b in &mut self.list {
            b.compact();
        }
        if self.list.len() < BRICKS_PER_CHUNK / 2 {
            let mut bits = self.mask;
            self.list.retain(|b| {
                let bit = 1u64 << bits.trailing_zeros();
                bits &= !bit;
                if *b == self.fill {
                    self.mask &= !bit;
                    false
                } else {
                    true
                }
            });
            self.list.shrink_to_fit();
            return;
        }
        // Count each candidate once. Resolve ties in first-slot order,
        // including when material ids belong to a game.
        let mut counts = [(None, 0u8); BRICKS_PER_CHUNK];
        let mut used = 0;
        for b in self.bricks() {
            let key = match b {
                Brick::Empty => None,
                Brick::Uniform(id) => Some(*id),
                _ => continue,
            };
            if let Some(c) = counts[..used].iter_mut().find(|c| c.0 == key) {
                c.1 += 1;
            } else {
                counts[used] = (key, 1);
                used += 1;
            }
        }
        let &(mat, n) = counts[..used].iter().rev().max_by_key(|c| c.1).unwrap_or(&(None, 0));
        let new_fill = mat.map_or(Brick::Empty, Brick::Uniform);
        let mut list = Vec::with_capacity(BRICKS_PER_CHUNK - n as usize);
        let mut mask = 0;
        let mut entries = std::mem::take(&mut self.list).into_iter();
        for i in 0..BRICKS_PER_CHUNK {
            let b = if self.mask & (1 << i) != 0 { entries.next().unwrap() } else { self.fill.clone() };
            if b != new_fill {
                mask |= 1 << i;
                list.push(b);
            }
        }
        self.fill = new_fill;
        self.mask = mask;
        self.list = list;
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Voxel {
    Unloaded,
    Air,
    Solid(MaterialId),
}

/// An edit operation. Material 0 (air) means "dig".
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum EditShape {
    Cell(IVec3),
    Sphere { center: IVec3, radius: f32 },
    Box { min: IVec3, max: IVec3 }, // half-open [min, max)
}

impl EditShape {
    /// Half-open cell bounds `[min, max)` containing every covered cell.
    pub fn bounds(&self) -> (IVec3, IVec3) {
        match *self {
            EditShape::Cell(c) => (c, c + IVec3::ONE),
            EditShape::Sphere { center, radius } => {
                let r = radius.ceil() as i32;
                (center - IVec3::splat(r), center + IVec3::splat(r + 1))
            }
            EditShape::Box { min, max } => (min, max),
        }
    }

    /// Same membership rule as [`EditShape::cells`].
    pub fn contains(&self, p: IVec3) -> bool {
        match *self {
            EditShape::Cell(c) => p == c,
            EditShape::Sphere { center, radius } => {
                let d = p - center;
                let r = radius.ceil() as i32;
                d.abs().max_element() <= r && ((d.x * d.x + d.y * d.y + d.z * d.z) as f32) <= radius * radius
            }
            EditShape::Box { min, max } => p.cmpge(min).all() && p.cmplt(max).all(),
        }
    }

    /// Cells covered by the shape, in a deterministic order.
    pub fn cells(&self) -> Vec<IVec3> {
        let mut v = Vec::new();
        self.for_each_cell(|p| v.push(p));
        v
    }

    /// Visit the covered cells in the order of [`EditShape::cells`] (z, y, x).
    pub fn for_each_cell(&self, mut f: impl FnMut(IVec3)) {
        self.for_each_row(|y, z, x0, x1| {
            for x in x0..x1 {
                f(IVec3::new(x, y, z));
            }
        });
    }

    /// Visit the covered cells as rows `(y, z, x0, x1)`, x in `[x0, x1)`, in
    /// the order of [`EditShape::cells`]. Every row of these shapes is one
    /// unbroken run.
    pub fn for_each_row(&self, mut f: impl FnMut(i32, i32, i32, i32)) {
        match *self {
            EditShape::Cell(p) => f(p.y, p.z, p.x, p.x + 1),
            EditShape::Sphere { center, radius } => {
                let r = radius.ceil() as i32;
                let r2 = radius * radius;
                for z in -r..=r {
                    for y in -r..=r {
                        // the run is symmetric around x = 0 and shrinks away from it
                        let inside = |x: i32| ((x * x + y * y + z * z) as f32) <= r2;
                        if !inside(0) {
                            continue;
                        }
                        let mut w = 0;
                        while w < r && inside(w + 1) {
                            w += 1;
                        }
                        f(center.y + y, center.z + z, center.x - w, center.x + w + 1);
                    }
                }
            }
            EditShape::Box { min, max } => {
                if min.x >= max.x {
                    return;
                }
                for z in min.z..max.z {
                    for y in min.y..max.y {
                        f(y, z, min.x, max.x);
                    }
                }
            }
        }
    }

    /// Does the shape cover any cell of the half-open box `[min, max)`?
    /// (Membership only gets harder away from the centre, so the box cell
    /// nearest the centre decides.)
    pub fn touches(&self, min: IVec3, max: IVec3) -> bool {
        match *self {
            EditShape::Box { min: a, max: b } => a.cmplt(max).all() && b.cmpgt(min).all(),
            EditShape::Cell(c) => c.cmpge(min).all() && c.cmplt(max).all(),
            EditShape::Sphere { center, .. } => self.contains(center.clamp(min, max - IVec3::ONE)),
        }
    }

    /// Does the shape cover every cell of the half-open box `[min, max)`?
    /// (For a sphere the box cell farthest from the centre decides.)
    pub fn covers(&self, min: IVec3, max: IVec3) -> bool {
        match *self {
            EditShape::Box { min: a, max: b } => a.cmple(min).all() && b.cmpge(max).all(),
            EditShape::Cell(c) => max - min == IVec3::ONE && c == min,
            EditShape::Sphere { center, .. } => {
                let hi = max - IVec3::ONE;
                let far = IVec3::select((center - min).cmpgt(hi - center), min, hi);
                self.contains(far)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditStatus {
    Accepted,
    /// The brush touches an unloaded chunk; nothing was changed.
    RejectedUnloaded,
    /// Same operation id was already applied; nothing was changed.
    Duplicate,
}

/// Change record produced by one edit: consumers (renderer, collision, water)
/// invalidate derived data from these coordinates.
#[derive(Clone, Debug, Default)]
pub struct ChangeSet {
    pub revision: u64,
    pub cells_changed: usize,
    /// Global brick coords whose contents changed (sorted, unique).
    pub bricks: Vec<IVec3>,
    /// Chunks revised exactly once by this edit (sorted, unique).
    pub chunks: Vec<IVec3>,
    /// The changed cells as they were written (see [`ChangeSet::runs`]). A
    /// brush row over empty or uniform bricks is one run, so a dig of a
    /// million cells is a few thousand records. A copy of the change set
    /// shares them.
    pub(crate) runs: Arc<Vec<CellRun>>,
    /// The same by the brick, of what was written so (strokes, a work of the
    /// builder's or taking one back). A part that comes loose has only these:
    /// a house is tens of thousands of bricks and millions of rows.
    pub(crate) swaps: Option<Arc<Vec<Swap>>>,
}

/// The cells of a brick that an edit changed from `old` to `new`. Where a
/// change is small and in many materials, as in masonry, these take a sixth
/// of what its runs do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Swap {
    pub brick: IVec3,
    pub old: MaterialId,
    pub new: MaterialId,
    pub cells: crate::bits::Bits,
}

impl ChangeSet {
    /// The changed cells, as runs along +x with one old and one new value
    /// each, in the order they were written.
    pub fn runs(&self) -> Arc<Vec<CellRun>> {
        match &self.swaps {
            Some(swaps) if self.runs.is_empty() => Arc::new(swaps.iter().flat_map(Swap::runs).collect()),
            _ => self.runs.clone(),
        }
    }

    /// Does it tell which cells changed? (What the water shows does not:
    /// nothing solid comes or goes with that. Where something does it always
    /// tells, however it was written.)
    pub fn tells_cells(&self) -> bool {
        !self.runs.is_empty() || self.swaps.as_ref().is_some_and(|s| !s.is_empty())
    }

    /// What changed by the brick: as it was written, or by the runs.
    pub(crate) fn by_brick(&self) -> Arc<Vec<Swap>> {
        self.swaps.clone().unwrap_or_else(|| Swap::of_runs(&self.runs).into())
    }

    /// What became what: the old material and the new one of all that
    /// changed, some of them more than once.
    pub fn turned(&self) -> impl Iterator<Item = (MaterialId, MaterialId)> + '_ {
        let swaps = self.swaps.as_deref();
        let runs = self.runs.iter().filter(move |_| swaps.is_none()).map(|r| (r.old, r.new));
        swaps.into_iter().flatten().map(|s| (s.old, s.new)).chain(runs)
    }
}

impl Swap {
    /// The same row by row.
    fn runs(&self) -> impl Iterator<Item = CellRun> + use<> {
        let s = *self;
        (0..BRICK * BRICK).flat_map(move |row| {
            let (y, z) = (row % BRICK, row / BRICK);
            let mut bits = s.cells[z as usize] >> (8 * y) & 0xFF;
            std::iter::from_fn(move || {
                let x = (bits != 0).then(|| bits.trailing_zeros())?;
                let len = (bits >> x).trailing_ones();
                bits &= !(((1 << len) - 1) << x);
                Some(CellRun { start: s.brick * BRICK + IVec3::new(x as i32, y, z), len, old: s.old, new: s.new })
            })
        })
    }

    /// Taking it back.
    pub(crate) fn back(&self) -> Patch {
        Patch { brick: self.brick, cells: self.cells, material: self.old }
    }

    /// The same change as these runs. Those of a brick follow one another.
    pub(crate) fn of_runs(runs: &[CellRun]) -> Vec<Self> {
        let mut place: crate::fasthash::FastMap<IVec3, u32> = Default::default();
        let mut bricks: Vec<Swaps> = vec![];
        let mut last = (IVec3::MAX, 0);
        for run in runs {
            for (a, b) in run.segments(BRICK) {
                let at = brick_of(a);
                if last.0 != at {
                    let new = bricks.len() as u32;
                    let i = *place.entry(at).or_insert(new);
                    if i == new {
                        bricks.push(Default::default());
                    }
                    last = (at, i as usize);
                }
                let c = cell_index_in_brick(a);
                Self::note(&mut bricks[last.1], at, (run.old, run.new), c / 64, (u64::MAX >> (63 - (b.x - a.x))) << (c % 64));
            }
        }
        bricks.into_iter().flatten().collect()
    }

    /// What of `cells` is not the same in `new` as in `old`, both what the
    /// brick `at` was at some time.
    fn between(at: IVec3, old: &Brick, new: &Brick, cells: &crate::bits::Bits) -> Swaps {
        let (old, new) = (old.cells_of(cells), new.cells_of(cells));
        let mut out = Swaps::new();
        for (i, (a, b)) in old.as_chunks::<8>().0.iter().zip(new.as_chunks::<8>().0).enumerate().filter(|(_, (a, b))| a != b) {
            let mut x = 0;
            while x < 8 {
                let n = (x..8).take_while(|&k| (a[k], b[k]) == (a[x], b[x])).count();
                if a[x] != b[x] {
                    Self::note(&mut out, at, (a[x], b[x]), i / 8, (0xFF >> (8 - n)) << (8 * (i % 8) + x));
                }
                x += n;
            }
        }
        out
    }

    /// Note that the cells `row` of word `z` of `brick` went from `old` to
    /// `new`; `of` are the brick's swaps so far.
    fn note(of: &mut Swaps, brick: IVec3, (old, new): (MaterialId, MaterialId), z: usize, row: u64) {
        let i = of.iter().position(|s| (s.old, s.new) == (old, new)).unwrap_or_else(|| {
            of.push(Self { brick, old, new, cells: crate::bits::NONE });
            of.len() - 1
        });
        of[i].cells[z] |= row;
    }
}

type Swaps = smallvec::SmallVec<[Swap; 4]>;

/// `len` cells from `start` along +x, each changed from `old` to `new`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellRun {
    pub start: IVec3,
    pub len: u32,
    pub old: MaterialId,
    pub new: MaterialId,
}

impl CellRun {
    /// The cells of the run, in +x order.
    pub fn cells(&self) -> impl Iterator<Item = IVec3> + use<> {
        let s = self.start;
        (0..self.len as i32).map(move |k| s + IVec3::new(k, 0, 0))
    }

    /// The cell after the last one.
    pub fn end(&self) -> IVec3 {
        self.start + IVec3::new(self.len as i32, 0, 0)
    }

    /// The run cut where x crosses a multiple of `step`: (first, last) cells
    /// of each piece, in +x order.
    pub fn segments(&self, step: i32) -> impl Iterator<Item = (IVec3, IVec3)> + use<> {
        let (s, e) = (self.start, self.start.x + self.len as i32);
        let mut x = s.x;
        std::iter::from_fn(move || {
            if x >= e {
                return None;
            }
            let stop = ((x.div_euclid(step) + 1) * step).min(e);
            let piece = (IVec3::new(x, s.y, s.z), IVec3::new(stop - 1, s.y, s.z));
            x = stop;
            Some(piece)
        })
    }
}

impl ChangeSet {
    /// (cell, old, new) for every changed cell, in write order.
    pub fn cells(&self) -> impl Iterator<Item = (IVec3, MaterialId, MaterialId)> + '_ {
        let runs = self.runs();
        (0..runs.len()).flat_map(move |i| {
            let r = runs[i];
            r.cells().map(move |p| (p, r.old, r.new))
        })
    }

    /// Record `len` changed cells from `start` (joined to the last run when
    /// they continue it with the same values).
    pub fn push_run(&mut self, start: IVec3, len: u32, old: MaterialId, new: MaterialId) {
        let runs = Arc::make_mut(&mut self.runs);
        if let Some(r) = runs.last_mut() {
            if r.old == old && r.new == new && r.end() == start {
                r.len += len;
                return;
            }
        }
        runs.push(CellRun { start, len, old, new });
    }
}

/// Runs split at brick faces (chunk faces are brick faces), with the box
/// they cover.
fn split_segments(runs: &[(IVec3, u32, MaterialId)]) -> (Vec<(IVec3, u32, MaterialId)>, IVec3, IVec3) {
    let count = runs.iter().map(|&(s, n, _)| ((s.x + n as i32 - 1).div_euclid(BRICK) - s.x.div_euclid(BRICK) + 1) as usize).sum();
    let mut segs = Vec::with_capacity(count);
    let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
    for &(s, n, m) in runs {
        lo = lo.min(s);
        hi = hi.max(s + IVec3::new(n as i32, 1, 1));
        let (mut x, end) = (s.x, s.x + n as i32);
        while x < end {
            let e = end.min((x.div_euclid(BRICK) + 1) * BRICK);
            segs.push((IVec3::new(x, s.y, s.z), (e - x) as u32, m));
            x = e;
        }
    }
    (segs, lo, hi)
}

/// Cells of one brick, as bits of x + 8 y by z, that are all to be set to
/// `material`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patch {
    pub brick: IVec3,
    pub cells: [u64; BRICK as usize],
    pub material: MaterialId,
}

/// Which of the cells that patches change are told ([`ChangeSet::swaps`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Told {
    /// Those of a brick where something solid comes or goes: a body may stand
    /// there, and what stands may lean on it. (Of water there is a lot in
    /// every tick, and nobody asks which cells it is.)
    #[default]
    Solid,
    All,
}

/// The brick `at` with all these `patches` of it, if that changes any of its
/// cells, how many, and what became what if it is to be `told`.
fn patched(at: IVec3, brick: &Brick, patches: &[Patch], told: Told) -> Option<(Brick, usize, Swaps)> {
    if let (Brick::Empty | Brick::Uniform(_), [p]) = (brick, patches) {
        if p.cells == [u64::MAX; BRICK as usize] {
            let (old, new) = (brick.get(0), p.material);
            let now = if new == AIR { Brick::Empty } else { Brick::Uniform(new) };
            let tell = told == Told::All || blocks_ray(old) || blocks_ray(new);
            let swap = tell.then_some(Swap { brick: at, old, new, cells: p.cells });
            return (old != new).then(|| (now, CELLS_PER_BRICK, swap.into_iter().collect()));
        }
    }
    let mut now = std::borrow::Cow::Borrowed(brick);
    let mut all = [0u64; BRICK as usize];
    let mut tell = told == Told::All;
    for p in patches {
        let there = now.bits_where(&|m| p.material == AIR || m == p.material);
        let set: [u64; BRICK as usize] = std::array::from_fn(|z| p.cells[z] & if p.material == AIR { there[z] } else { !there[z] });
        if set == [0; BRICK as usize] {
            continue;
        }
        tell = tell || blocks_ray(p.material) || crate::bits::meet(&set, &now.bits_where(&blocks_ray));
        let cells = now.to_mut().cells_mut();
        for (z, mut left) in set.into_iter().enumerate() {
            all[z] |= left;
            while left != 0 {
                let from = left.trailing_zeros();
                let len = (left >> from).trailing_ones();
                left &= !((u64::MAX >> (64 - len)) << from);
                let from = 64 * z + from as usize;
                cells[from..from + len as usize].fill(p.material);
            }
        }
    }
    let n = all.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    (n > 0).then(|| {
        let swaps = if tell { Swap::between(at, brick, &now, &all) } else { Swaps::new() };
        let mut brick = now.into_owned();
        brick.compact();
        (brick, n, swaps)
    })
}

/// So many old chunks are let go of on the spot.
const FEW_CHUNKS: usize = 64;
/// Chunks counted at a time for [`World::stats`].
const STATS_AT_ONCE: usize = 1024;

/// Patches with the chunks they make, see [`World::prepare_patches`].
#[derive(Default)]
pub(crate) struct PreparedPatches {
    /// Those of a chunk side by side, in the order of the chunks and of
    /// their bricks.
    patches: Vec<Patch>,
    /// Empty: not made yet.
    chunks: Vec<Repainted>,
    /// The bricks that change, in order.
    bricks: Vec<IVec3>,
    /// The changes that are told, in rows along x.
    swaps: Vec<Swap>,
    told: Told,
}

/// A chunk with its patches.
struct Repainted {
    at: IVec3,
    patches: std::ops::Range<usize>,
    /// The chunk they were painted on, and what became of it if they change
    /// anything: these slots, so many cells.
    base: Option<Arc<Chunk>>,
    now: Option<Arc<Chunk>>,
    slots: u64,
    cells: usize,
    swaps: Vec<Swap>,
}

/// The bricks of these chunks that change, in order.
fn bricks_of(chunks: &[Repainted]) -> Vec<IVec3> {
    let of = |c: &Repainted| {
        let (at, slots) = (c.at * BRICKS_PER_AXIS, c.slots);
        (0..64).filter(move |i| slots >> i & 1 != 0).map(move |i| at + IVec3::new(i % 4, i / 4 % 4, i / 16))
    };
    let mut all: Vec<_> = chunks.iter().flat_map(of).collect();
    all.sort_unstable_by_key(|b| b.to_array());
    all
}

impl Patch {
    /// Its chunk, and its brick's slot there.
    fn place(&self) -> (IVec3, usize) {
        let n = IVec3::splat(BRICKS_PER_AXIS);
        (self.brick.div_euclid(n), brick_slot(self.brick.rem_euclid(n) * BRICK))
    }
}

impl PreparedPatches {
    /// Those of one brick are painted in their order.
    pub(crate) fn new(mut patches: Vec<Patch>, told: Told) -> Self {
        patches.sort_by_cached_key(|p| {
            let (chunk, slot) = p.place();
            (chunk.to_array(), slot)
        });
        Self { patches, told, ..Self::default() }
    }

    /// List what the chunks change.
    fn list(&mut self) {
        self.bricks = bricks_of(&self.chunks);
        self.swaps = self.chunks.iter().flat_map(|c| &c.swaps).copied().collect();
        self.swaps.sort_by_key(|s| (s.brick.z, s.brick.y, s.brick.x));
    }

    pub(crate) fn patches(&self) -> &[Patch] {
        &self.patches
    }

    /// To take cells out of patches of land that has changed since.
    pub(crate) fn patches_mut(&mut self) -> &mut [Patch] {
        &mut self.patches
    }
}

/// Consecutive segments in one chunk (they share one table lookup).
fn group_segments(segs: &[(IVec3, u32, MaterialId)]) -> Vec<(IVec3, std::ops::Range<usize>)> {
    let mut groups = vec![];
    let mut i = 0;
    while i < segs.len() {
        let c = split_cell(segs[i].0).0;
        let mut j = i + 1;
        while j < segs.len() && split_cell(segs[j].0).0 == c {
            j += 1;
        }
        groups.push((c, i..j));
        i = j;
    }
    groups
}

/// Write segments (each inside one brick, all in chunk `ch`), and record what
/// that changes.
fn fill_group(ch: &mut Chunk, segs: &[(IVec3, u32, MaterialId)], out: &mut ChangeSet, flags: &mut BrickFlags) {
    for &(p, n, m) in segs {
        let l0 = split_cell(p).1;
        let (slot, base) = (brick_slot(l0), cell_index_in_brick(l0));
        // nothing to write: no copy of a fill brick; a dense brick finds
        // that out itself, on the way
        let unchanged = match ch.brick(slot) {
            Brick::Empty => m == AIR,
            Brick::Uniform(u) => *u == m,
            Brick::Mixed(_) => false,
            b @ Brick::Packed(_) => (0..n as usize).all(|k| b.get(base + k) == m),
        };
        if unchanged {
            continue;
        }
        let mut changed = false;
        ch.brick_mut(slot).fill_runs(base, n as usize, m, |k, len, old| {
            out.push_run(p + IVec3::X * k as i32, len as u32, old, m);
            changed = true;
        });
        if changed {
            flags.list(brick_of(p), &mut out.bricks);
        }
    }
}

/// Per-brick flags over a brush's brick box: dense when the box is small
/// enough, else hashed.
struct BrickFlags {
    lo: IVec3,
    d: IVec3,
    dense: Vec<u8>,
    sparse: crate::fasthash::FastMap<(i32, i32, i32), u8>,
}

impl BrickFlags {
    /// first run in the brick listed
    const LISTED: u8 = 1;
    /// the brush covers the whole brick
    const COVERED: u8 = 2;

    fn new(lo: IVec3, hi: IVec3) -> Self {
        let (lo, top) = (lo.div_euclid(IVec3::splat(BRICK)), (hi - IVec3::ONE).div_euclid(IVec3::splat(BRICK)));
        let d = (top - lo + IVec3::ONE).max(IVec3::ZERO);
        let n = d.x as i64 * d.y as i64 * d.z as i64;
        let dense = if n <= 1 << 22 { vec![0u8; n as usize] } else { vec![] };
        BrickFlags { lo, d, dense, sparse: Default::default() }
    }

    fn get(&mut self, b: IVec3) -> &mut u8 {
        if !self.dense.is_empty() {
            let l = b - self.lo;
            if l.cmpge(IVec3::ZERO).all() && l.cmplt(self.d).all() {
                return &mut self.dense[(l.x + self.d.x * (l.y + self.d.y * l.z)) as usize];
            }
        }
        self.sparse.entry((b.x, b.y, b.z)).or_insert(0)
    }

    /// Put `b` in the list, unless it is there; true if it was not.
    fn list(&mut self, b: IVec3, bricks: &mut Vec<IVec3>) -> bool {
        let flags = self.get(b);
        let new = *flags & Self::LISTED == 0;
        *flags |= Self::LISTED;
        if new {
            bricks.push(b);
        }
        new
    }
}

/// Chunks along each side of a [`Block`], and in it.
pub(crate) const BLOCK: i32 = 4;
const IN_BLOCK: usize = (BLOCK * BLOCK * BLOCK) as usize;
/// Tables the blocks are spread over.
const SHARDS: usize = 256;

/// The chunks of 4 x 4 x 4 places side by side.
#[derive(Clone)]
struct Block {
    chunks: [Option<Arc<Chunk>>; IN_BLOCK],
    /// The layers of bricks, a bit each, that may have water in them: known
    /// from when it is first asked for until the block is next written.
    wet: std::sync::OnceLock<u16>,
    /// The same of each chunk by itself, so that a block that is written at
    /// every tick has only that chunk gone over again.
    of: [Layers; IN_BLOCK],
}

/// Four layers of a chunk, a bit each, once somebody has looked. Whoever
/// looks finds the same.
struct Layers(std::sync::atomic::AtomicU8);

impl Layers {
    const UNKNOWN: u8 = u8::MAX;

    fn or_look(&self, look: impl FnOnce() -> u8) -> u8 {
        use std::sync::atomic::Ordering::Relaxed;
        match self.0.load(Relaxed) {
            Self::UNKNOWN => {
                let found = look();
                self.0.store(found, Relaxed);
                found
            }
            known => known,
        }
    }
}

impl Default for Layers {
    fn default() -> Self {
        Self(Self::UNKNOWN.into())
    }
}

impl Clone for Layers {
    fn clone(&self) -> Self {
        Self(self.0.load(std::sync::atomic::Ordering::Relaxed).into())
    }
}

impl Default for Block {
    fn default() -> Self {
        Self { chunks: [const { None }; IN_BLOCK], wet: Default::default(), of: std::array::from_fn(|_| Layers::default()) }
    }
}

impl Block {
    /// The block of a map, to write to its chunk at place `i`.
    fn write(this: &mut Arc<Self>, i: usize) -> &mut Self {
        let block = Arc::make_mut(this);
        block.wet.take();
        block.of[i] = Layers::default();
        block
    }

    /// The same to write to any of them.
    fn write_all(this: &mut Arc<Self>) -> &mut Self {
        let block = Self::write(this, 0);
        block.of = std::array::from_fn(|_| Layers::default());
        block
    }

    fn wet(&self) -> u16 {
        let of = |i: usize, c: &Chunk| u16::from(self.of[i].or_look(|| c.layers_of(crate::material::ids::WATER))) << (i & 12);
        *self.wet.get_or_init(|| self.chunks.iter().enumerate().fold(0, |all, (i, c)| all | c.as_ref().map_or(0, |c| of(i, c))))
    }
}

type Shard = crate::fasthash::FastMap<IVec3, Arc<Block>>;

/// The chunks of a world by their coordinates. A copy (for another thread,
/// while this one goes on writing) shares all of it. What is written then is
/// copied first, and only that: the directory, one small table and one block
/// for a change, however large the world is.
#[derive(Clone)]
pub(crate) struct ChunkMap {
    shards: Arc<Vec<Arc<Shard>>>,
    len: usize,
    /// No chunk was ever put lower.
    lowest: i32,
}

impl Default for ChunkMap {
    fn default() -> Self {
        // Empty tables share one allocation until their first write.
        let empty = Arc::new(Shard::default());
        Self { shards: Arc::new(vec![empty; SHARDS]), len: 0, lowest: i32::MAX }
    }
}

/// Reads the cells of a world one after another. The brick read last is
/// kept: cells along a path lie in the same one, and only a step into
/// another looks its chunk up.
pub(crate) struct Cells<'a> {
    world: &'a World,
    at: IVec3,
    brick: Option<&'a Brick>,
}

impl<'a> Cells<'a> {
    pub(crate) fn new(world: &'a World) -> Self {
        Self { world, at: IVec3::ZERO, brick: world.brick(IVec3::ZERO) }
    }

    /// The coordinate of the brick a cell is in, along one axis.
    const SHIFT: u32 = BRICK.trailing_zeros();

    #[inline]
    fn brick(&mut self, at: IVec3) -> Option<&'a Brick> {
        if at != self.at {
            self.at = at;
            self.brick = self.world.brick(at);
        }
        self.brick
    }

    /// As [`World::material`].
    #[inline]
    pub(crate) fn material(&mut self, p: IVec3) -> MaterialId {
        const _: () = assert!(BRICK == 1 << Cells::SHIFT);
        let Some(brick) = self.brick(IVec3::new(p.x >> Self::SHIFT, p.y >> Self::SHIFT, p.z >> Self::SHIFT)) else { return AIR };
        let l = IVec3::new(p.x & (BRICK - 1), p.y & (BRICK - 1), p.z & (BRICK - 1));
        brick.get((l.x + l.y * BRICK + l.z * BRICK * BRICK) as usize)
    }
}

impl ChunkMap {
    /// The block of a chunk, and its place there.
    #[inline]
    fn place(c: &IVec3) -> (IVec3, usize) {
        const _: () = assert!(BLOCK == 4);
        (IVec3::new(c.x >> 2, c.y >> 2, c.z >> 2), ((c.x & 3) | (c.y & 3) << 2 | (c.z & 3) << 4) as usize)
    }

    /// The chunk of block `b` at place `i`.
    fn coords(b: IVec3, i: usize) -> IVec3 {
        let i = i as i32;
        b * BLOCK + IVec3::new(i & 3, i >> 2 & 3, i >> 4)
    }

    #[inline]
    fn index_of(b: IVec3) -> usize {
        let [x, y, z] = b.to_array().map(|v| v as u32);
        (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ z.wrapping_mul(83_492_791)) as usize & (SHARDS - 1)
    }

    fn shard_mut(&mut self, b: IVec3) -> &mut Shard {
        Arc::make_mut(&mut Arc::make_mut(&mut self.shards)[Self::index_of(b)])
    }

    /// Block `b`, to write to its chunk at place `i`.
    fn block_mut(&mut self, b: IVec3, i: usize) -> Option<&mut Block> {
        self.shard_mut(b).get_mut(&b).map(|block| Block::write(block, i))
    }

    #[inline]
    pub(crate) fn shared(&self, c: &IVec3) -> Option<&Arc<Chunk>> {
        let (b, i) = Self::place(c);
        self.shards[Self::index_of(b)].get(&b)?.chunks[i].as_ref()
    }

    /// The chunks at (`x`, `z`) from `from` down to `to`. Each block of them
    /// is looked up once.
    pub(crate) fn down(&self, x: i32, z: i32, from: i32, to: i32) -> impl Iterator<Item = (i32, &Chunk)> + '_ {
        let of = move |y: i32| {
            let b = IVec3::new(x.div_euclid(BLOCK), y, z.div_euclid(BLOCK));
            Some((y, self.shards[Self::index_of(b)].get(&b)?))
        };
        let blocks = (to.div_euclid(BLOCK)..=from.div_euclid(BLOCK)).rev().filter_map(of);
        blocks.flat_map(move |(y, block)| {
            let within = (y * BLOCK..(y + 1) * BLOCK).rev().filter(move |y| (to..=from).contains(y));
            within.filter_map(move |y| Some((y, block.chunks[Self::place(&IVec3::new(x, y, z)).1].as_deref()?)))
        })
    }

    /// Is there a chunk anywhere under `c`?
    fn under(&self, c: IVec3) -> bool {
        c.y > self.lowest && self.down(c.x, c.z, c.y - 1, self.lowest).next().is_some()
    }

    /// May there be water in the box of cells from `lo` to `hi`? (No if
    /// there is none, but it may be next to it.)
    fn may_be_wet(&self, lo: IVec3, hi: IVec3) -> bool {
        const SIDE: i32 = BLOCK * CHUNK;
        let (a, b) = (lo.div_euclid(IVec3::splat(SIDE)), hi.div_euclid(IVec3::splat(SIDE)));
        // the layers from `lo` to `hi` in a block
        let layers = |y: i32| {
            let of = |cell: i32| (cell - y * SIDE).clamp(0, SIDE - 1) / BRICK;
            (u16::MAX << of(lo.y)) & (u16::MAX >> (15 - of(hi.y)))
        };
        let wet = |at: IVec3| self.shards[Self::index_of(at)].get(&at).is_some_and(|block| block.wet() & layers(at.y) != 0);
        (a.y..=b.y).any(|y| (a.z..=b.z).any(|z| (a.x..=b.x).any(|x| wet(IVec3::new(x, y, z)))))
    }

    #[inline]
    pub(crate) fn get(&self, c: &IVec3) -> Option<&Chunk> {
        self.shared(c).map(|a| &**a)
    }

    fn slot_mut(&mut self, c: &IVec3) -> Option<&mut Arc<Chunk>> {
        // (nothing is copied for a chunk that is not there)
        self.shared(c)?;
        let (b, i) = Self::place(c);
        self.block_mut(b, i)?.chunks[i].as_mut()
    }

    pub(crate) fn get_mut(&mut self, c: &IVec3) -> Option<&mut Chunk> {
        self.slot_mut(c).map(Arc::make_mut)
    }

    pub(crate) fn get_or_default(&mut self, c: IVec3) -> &mut Chunk {
        if !self.contains_key(&c) {
            self.insert_shared(c, Arc::default());
        }
        self.get_mut(&c).expect("it was put there")
    }

    pub(crate) fn contains_key(&self, c: &IVec3) -> bool {
        self.shared(c).is_some()
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    fn all(&self) -> impl Iterator<Item = (IVec3, &Arc<Chunk>)> {
        let blocks = self.shards.iter().flat_map(|s| s.iter());
        blocks.flat_map(|(&b, block)| (0..).zip(&block.chunks).filter_map(move |(i, c)| Some((Self::coords(b, i), c.as_ref()?))))
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.all().map(|(c, _)| c)
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &Chunk> {
        self.all().map(|(_, a)| &**a)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (IVec3, &Chunk)> {
        self.all().map(|(c, a)| (c, &**a))
    }

    fn blocks_mut(&mut self) -> impl Iterator<Item = (&IVec3, &mut Block)> {
        let shards = Arc::make_mut(&mut self.shards).iter_mut().filter(|s| !s.is_empty());
        shards.flat_map(|s| Arc::make_mut(s).iter_mut()).map(|(b, block)| (b, Block::write_all(block)))
    }

    fn shared_mut(&mut self) -> impl Iterator<Item = &mut Arc<Chunk>> {
        self.blocks_mut().flat_map(|(_, block)| block.chunks.iter_mut().flatten())
    }

    /// Streaming can borrow generated terrain from the column cache until
    /// the first edit. Returning the Arc avoids a deep copy on eviction.
    pub(crate) fn insert_shared(&mut self, c: IVec3, chunk: Arc<Chunk>) {
        self.lowest = self.lowest.min(c.y);
        let (b, i) = Self::place(&c);
        let block = Block::write(self.shard_mut(b).entry(b).or_default(), i);
        let was = block.chunks[i].replace(chunk);
        self.len += usize::from(was.is_none());
    }

    pub(crate) fn remove_shared(&mut self, c: &IVec3) -> Option<Arc<Chunk>> {
        self.shared(c)?;
        let (b, i) = Self::place(c);
        let block = self.block_mut(b, i)?;
        let was = block.chunks[i].take();
        if block.chunks.iter().all(Option::is_none) {
            self.shard_mut(b).remove(&b);
        }
        self.len -= 1;
        was
    }

    pub(crate) fn remove(&mut self, c: &IVec3) -> Option<Chunk> {
        self.remove_shared(c).map(Arc::unwrap_or_clone)
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&IVec3, &Chunk) -> bool) {
        let mut left = 0;
        for shard in Arc::make_mut(&mut self.shards).iter_mut().filter(|s| !s.is_empty()) {
            Arc::make_mut(shard).retain(|&b, block| {
                let block = Block::write_all(block);
                let mut any = false;
                for (i, slot) in block.chunks.iter_mut().enumerate() {
                    if slot.as_ref().is_some_and(|c| !keep(&Self::coords(b, i), c)) {
                        *slot = None;
                    }
                    left += usize::from(slot.is_some());
                    any |= slot.is_some();
                }
                any
            });
        }
        self.len = left;
    }
}

impl std::ops::Index<&IVec3> for ChunkMap {
    type Output = Chunk;
    fn index(&self, c: &IVec3) -> &Chunk {
        self.get(c).expect("no such chunk")
    }
}

#[derive(Default)]
pub struct World {
    pub(crate) chunks: ChunkMap,
    pub revision: u64,
    pub(crate) applied_ops: std::collections::HashSet<u64>,
    /// One bit per brick changed since the last drain, grouped by chunk.
    dirty_bricks: crate::fasthash::FastMap<IVec3, u64>,
    /// Every brick is dirty (fresh world / load); avoids a set of millions of entries.
    dirty_all: bool,
}

impl World {
    pub fn new() -> Self {
        Self::default()
    }

    /// A copy of the cells alone (no edit history, nothing dirty), for work
    /// on another thread while this one changes. Cheap: the chunks are
    /// shared until one of the two worlds writes them.
    pub fn snapshot(&self) -> World {
        World { chunks: self.chunks.clone(), revision: self.revision, ..World::default() }
    }

    /// An all-air world of `chunks` chunks from the origin, to be filled
    /// with [`World::fill_box`] and [`World::set_raw`] before a simulation
    /// takes it.
    pub fn with_chunks(chunks: IVec3) -> Self {
        let mut w = Self::new();
        w.mark_all_dirty();
        for z in 0..chunks.z {
            for y in 0..chunks.y {
                for x in 0..chunks.x {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        w
    }

    /// A world of `chunks` chunks from the origin, made brick by brick on
    /// every core: `column` works out what all bricks over (x, z) share (how
    /// high the land lies there), and `brick` makes the one at a height of
    /// it, all three counted in bricks. A brick of one material is best given
    /// as [`Brick::Uniform`]: most of a land is, and then takes no work.
    pub fn of_columns<C>(chunks: IVec3, column: impl Fn(i32, i32) -> C + Sync, brick: impl Fn(&C, IVec3) -> Brick + Sync) -> Self {
        let over: Vec<IVec3> = (0..chunks.z).flat_map(|z| (0..chunks.x).map(move |x| IVec3::new(x, 0, z))).collect();
        const N: i32 = BRICKS_PER_AXIS;
        let made = crate::crew::map(&over, |&c| {
            let columns: Vec<C> = (0..N * N).map(|i| column(c.x * N + i % N, c.z * N + i / N)).collect();
            let one = |y: i32| {
                let bricks = (0..N * N * N).map(|slot| {
                    let l = IVec3::new(slot % N, slot / N % N, slot / (N * N));
                    let mut brick = brick(&columns[(l.x + l.z * N) as usize], (c + IVec3::Y * y) * N + l);
                    brick.compact();
                    brick
                });
                let mut chunk = Chunk::of(bricks);
                chunk.compact();
                chunk.shared()
            };
            (0..chunks.y).map(one).collect::<Vec<_>>()
        });
        let mut w = Self::new();
        w.mark_all_dirty();
        for (c, up) in over.into_iter().zip(made) {
            for (y, chunk) in (0..).zip(up) {
                w.insert_shared_chunk(c + IVec3::Y * y, chunk);
            }
        }
        w
    }

    /// Generator-side fill of the cells from `min` up to `max` (exclusive):
    /// no revision, no undo, chunks made as needed. Call [`World::compact_all`]
    /// when done.
    pub fn fill_box(&mut self, min: IVec3, max: IVec3, m: MaterialId) {
        if min.cmpge(max).any() {
            return;
        }
        // the parts of the box in cubes of `size` cells: their index and
        // their first and last cells
        let cubes = |lo: IVec3, hi: IVec3, size: i32| {
            let (a, b) = (lo.div_euclid(IVec3::splat(size)), (hi - 1).div_euclid(IVec3::splat(size)));
            let keys = (a.z..=b.z).flat_map(move |z| (a.y..=b.y).flat_map(move |y| (a.x..=b.x).map(move |x| IVec3::new(x, y, z))));
            keys.map(move |k| (k, lo.max(k * size), hi.min(k * size + size)))
        };
        let whole = |lo: IVec3, hi: IVec3, size: i32| hi - lo == IVec3::splat(size);
        for (c, lo, hi) in cubes(min, max, CHUNK) {
            if whole(lo, hi, CHUNK) {
                let chunk = if m == AIR { Chunk::default() } else { Chunk::uniform(m) };
                self.chunks.insert_shared(c, chunk.shared());
                continue;
            }
            let chunk = self.ensure_chunk(c);
            for (b, lo, hi) in cubes(lo, hi, BRICK) {
                let slot = brick_slot((b * BRICK).rem_euclid(IVec3::splat(CHUNK)));
                if whole(lo, hi, BRICK) {
                    *chunk.brick_mut(slot) = if m == AIR { Brick::Empty } else { Brick::Uniform(m) };
                    chunk.compact_slot(slot);
                    continue;
                }
                let brick = chunk.brick_mut(slot);
                for (z, y) in (lo.z..hi.z).flat_map(|z| (lo.y..hi.y).map(move |y| (z, y))) {
                    brick.fill(cell_index_in_brick(IVec3::new(lo.x, y, z)), (hi.x - lo.x) as usize, m, |_, _| {});
                }
            }
        }
    }

    pub fn ensure_chunk(&mut self, c: IVec3) -> &mut Chunk {
        self.chunks.get_or_default(c)
    }

    pub fn chunk(&self, c: IVec3) -> Option<&Chunk> {
        self.chunks.get(&c)
    }

    /// Chunk `c` to share with another world ([`World::insert_shared_chunk`]):
    /// neither sees what is later written to the other.
    pub fn shared_chunk(&self, c: IVec3) -> Option<&Arc<Chunk>> {
        self.chunks.shared(&c)
    }

    /// Whether anything is loaded in the column of chunk `c` below it. Only
    /// that column is looked at, from there down to the first one.
    pub fn loaded_under(&self, c: IVec3) -> bool {
        self.chunks.under(c)
    }

    pub fn chunk_coords(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.chunks.keys()
    }

    pub fn unload_chunk(&mut self, c: IVec3) -> Option<Chunk> {
        self.chunks.remove(&c)
    }

    pub fn insert_chunk(&mut self, c: IVec3, chunk: Chunk) {
        self.insert_shared_chunk(c, chunk.shared());
    }

    /// [`World::insert_chunk`] without a copy of the cells.
    pub fn insert_shared_chunk(&mut self, c: IVec3, chunk: Arc<Chunk>) {
        self.chunks.insert_shared(c, chunk);
        if self.dirty_all {
            return;
        }
        self.dirty_bricks.insert(c, u64::MAX);
    }

    /// A world of these chunks, nothing dirty.
    pub(crate) fn of_chunks(parts: Vec<Vec<(IVec3, Arc<Chunk>)>>) -> Self {
        let mut chunks = ChunkMap::default();
        for (c, ch) in parts.into_iter().flatten() {
            chunks.insert_shared(c, ch);
        }
        World { chunks, ..World::default() }
    }

    /// Put in a chunk that holds what the generator makes there (loading
    /// land, see [`crate::stream`]): nothing to redraw, no revision.
    pub(crate) fn insert_generated(&mut self, c: IVec3, chunk: Arc<Chunk>) {
        self.chunks.insert_shared(c, chunk);
    }

    pub fn get(&self, p: IVec3) -> Voxel {
        let (c, l) = split_cell(p);
        match self.chunks.get(&c) {
            None => Voxel::Unloaded,
            Some(ch) => match ch.get(l) {
                AIR => Voxel::Air,
                m => Voxel::Solid(m),
            },
        }
    }

    /// The parts of `runs` (start, length along x, material) where
    /// `keep(material in the world, the run's material)` holds, in order;
    /// unloaded chunks are left out. Empty and uniform bricks are decided
    /// a brick row at a time, so a large write into open air costs about as
    /// much as the write itself.
    pub fn runs_where(&self, runs: &[(IVec3, u32, MaterialId)], keep: impl Fn(MaterialId, MaterialId) -> bool) -> Vec<(IVec3, u32, MaterialId)> {
        let mut out: Vec<(IVec3, u32, MaterialId)> = Vec::with_capacity(runs.len());
        let mut push = |p: IVec3, n: u32, m: MaterialId| {
            if let Some((q, k, w)) = out.last_mut() {
                if *w == m && q.y == p.y && q.z == p.z && q.x + *k as i32 == p.x {
                    *k += n;
                    return;
                }
            }
            out.push((p, n, m));
        };
        let mut cached: Option<(IVec3, Option<&Chunk>)> = None;
        for &(start, n, m) in runs {
            let end = start.x + n as i32;
            let mut x = start.x;
            while x < end {
                let p = IVec3::new(x, start.y, start.z);
                let (c, l) = split_cell(p);
                // to the end of this brick's row, or of the run
                let stop = (x - (l.x & (BRICK - 1)) + BRICK).min(end);
                let ch = match cached {
                    Some((k, ch)) if k == c => ch,
                    _ => {
                        let ch = self.chunks.get(&c);
                        cached = Some((c, ch));
                        ch
                    }
                };
                if let Some(ch) = ch {
                    let b = ch.brick(brick_slot(l));
                    match b {
                        Brick::Empty | Brick::Uniform(_) => {
                            if keep(b.get(0), m) {
                                push(p, (stop - x) as u32, m);
                            }
                        }
                        _ => {
                            let i0 = cell_index_in_brick(l);
                            for k in 0..stop - x {
                                if keep(b.get(i0 + k as usize), m) {
                                    push(p + IVec3::X * k, 1, m);
                                }
                            }
                        }
                    }
                }
                x = stop;
            }
        }
        out
    }

    /// Material at a cell; unloaded reads as air.
    #[inline]
    pub fn material(&self, p: IVec3) -> MaterialId {
        let (c, l) = split_cell(p);
        self.chunks.get(&c).map_or(AIR, |ch| ch.get(l))
    }

    /// May there be water in the box of cells from `lo` to `hi`, both
    /// included? A quick look, whatever the box: it says yes to some boxes
    /// that water is only close to, and no to none that has any.
    pub(crate) fn may_be_wet(&self, lo: IVec3, hi: IVec3) -> bool {
        self.chunks.may_be_wet(lo, hi)
    }

    /// How far the surface of the water is over the point `p` in it, in cells;
    /// 0 when p is not in standing water.
    pub fn water_over(&self, p: Vec3) -> f32 {
        let cell = p.floor().as_ivec3();
        let top = (cell.y..).find(|&y| self.material(IVec3::new(cell.x, y, cell.z)) != crate::material::ids::WATER);
        top.filter(|&y| y > cell.y).map_or(0.0, |y| y as f32 - p.y)
    }

    /// Is there something at a cell that a ray stops at (not air or water)?
    #[inline]
    pub fn is_solid(&self, p: IVec3) -> bool {
        crate::material::blocks_ray(self.material(p))
    }

    /// Brick at a global brick coordinate (None when the chunk is unloaded).
    pub fn brick(&self, b: IVec3) -> Option<&Brick> {
        let c = IVec3::new(b.x.div_euclid(4), b.y.div_euclid(4), b.z.div_euclid(4));
        let l = IVec3::new(b.x.rem_euclid(4), b.y.rem_euclid(4), b.z.rem_euclid(4));
        self.chunks.get(&c).map(|ch| ch.brick((l.x + l.y * 4 + l.z * 16) as usize))
    }

    /// Replace the brick at a global brick coordinate (stored compacted);
    /// true when it held something else. No revision and no dirty mark:
    /// for derived copies of a world (the distant levels of detail).
    pub fn put_brick(&mut self, b: IVec3, mut brick: Brick) -> bool {
        let c = b.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
        let l = b.rem_euclid(IVec3::splat(BRICKS_PER_AXIS));
        let slot = (l.x + l.y * BRICKS_PER_AXIS + l.z * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize;
        brick.compact();
        if self.chunks.get(&c).map_or(brick == Brick::Empty, |ch| *ch.brick(slot) == brick) {
            return false;
        }
        let ch = self.ensure_chunk(c);
        *ch.brick_mut(slot) = brick;
        ch.compact_slot(slot);
        true
    }

    /// [`World::put_brick`] for many bricks, that are to be what they are in
    /// `other`: a house that comes down is a hundred thousand. Returns those
    /// that were something else, chunk by chunk.
    pub fn follow_bricks(&mut self, other: &World, bricks: &[IVec3]) -> Vec<IVec3> {
        let mut bricks = std::borrow::Cow::from(bricks);
        if !bricks.is_sorted_by(|a, b| brick_order(*a) < brick_order(*b)) {
            bricks.to_mut().sort_unstable_by_key(|b| brick_order(*b));
        }
        let place = |b: &IVec3| b.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
        let runs: Vec<&[IVec3]> = bricks.chunk_by(|a, b| place(a) == place(b)).collect();
        let nothing = Chunk::default();
        let follow = |run: &&[IVec3]| {
            let c = place(&run[0]);
            let (was, is) = (self.chunks.get(&c).unwrap_or(&nothing), other.chunks.get(&c).unwrap_or(&nothing));
            let (mut now, mut changed): (Option<Chunk>, Vec<IVec3>) = (None, vec![]);
            for &b in *run {
                let slot = brick_slot((b - c * BRICKS_PER_AXIS) * BRICK);
                if now.as_ref().unwrap_or(was).brick(slot) == is.brick(slot) {
                    continue;
                }
                let mut brick = is.brick(slot).clone();
                brick.compact();
                if *was.brick(slot) != brick {
                    now.get_or_insert_with(|| was.clone()).put_brick(slot, brick);
                    changed.push(b);
                }
            }
            (c, now.map(Arc::new), changed)
        };
        let made = crate::crew::batches(&runs, |some| some.iter().map(follow).collect::<Vec<_>>());
        let (mut all, mut old) = (vec![], vec![]);
        for (c, now, changed) in made.into_iter().flatten() {
            if let Some(now) = now {
                old.extend(self.chunks.shared(&c).cloned());
                self.chunks.insert_shared(c, now);
                all.extend(changed);
            }
        }
        if old.len() > FEW_CHUNKS {
            // (it takes a while to let go of all that was there)
            crate::crew::spawn(move || drop(old));
        }
        all
    }

    /// Generator-side write: no revision, creates the chunk if needed.
    pub fn set_raw(&mut self, p: IVec3, m: MaterialId) -> MaterialId {
        let (c, l) = split_cell(p);
        self.ensure_chunk(c).set(l, m)
    }

    pub fn compact_all(&mut self) {
        for slot in self.chunks.shared_mut() {
            if !slot.is_collapsed() {
                Arc::make_mut(slot).compact();
            }
            if slot.is_collapsed() {
                *slot = Chunk::clone(slot).shared();
            }
        }
    }

    pub fn mark_all_dirty(&mut self) {
        self.dirty_all = true;
        self.dirty_bricks.clear();
    }

    /// Forget pending changes (the consumer rebuilt from the whole world).
    pub fn clear_dirty(&mut self) {
        self.dirty_all = false;
        self.dirty_bricks.clear();
    }

    /// The bricks that changed since the last time, chunk by chunk
    /// (`brick_order`).
    pub fn drain_dirty_bricks(&mut self) -> Vec<IVec3> {
        if std::mem::take(&mut self.dirty_all) {
            self.dirty_bricks.extend(self.chunks.keys().map(|c| (c, u64::MAX)));
        }
        let mut chunks: Vec<(IVec3, u64)> = self.dirty_bricks.drain().collect();
        chunks.sort_unstable_by_key(|&(c, _)| brick_order(c * BRICKS_PER_AXIS));
        let mut v = Vec::with_capacity(chunks.iter().map(|c| c.1.count_ones() as usize).sum());
        for (chunk, mut mask) in chunks {
            while mask != 0 {
                let i = mask.trailing_zeros() as i32;
                mask &= mask - 1;
                v.push(chunk * BRICKS_PER_AXIS + IVec3::new(i % 4, (i / 4) % 4, i / 16));
            }
        }
        v
    }

    /// Apply an edit as one transaction. Each touched chunk is revised once.
    /// Bricks the brush covers whole are written as one value; the others
    /// cell by cell. The change record is the same as [`World::write_cells`]
    /// of the brush's cells would give.
    pub fn apply_edit(&mut self, op_id: u64, shape: EditShape, material: MaterialId) -> (EditStatus, ChangeSet) {
        if self.applied_ops.contains(&op_id) {
            return (EditStatus::Duplicate, ChangeSet { revision: self.revision, ..Default::default() });
        }
        // Reject atomically if the brush touches an unloaded chunk.
        let (lo, hi) = shape.bounds();
        let (c0, c1) = (split_cell(lo).0, split_cell(hi - IVec3::ONE).0);
        for cz in c0.z..=c1.z {
            for cy in c0.y..=c1.y {
                for cx in c0.x..=c1.x {
                    let c = IVec3::new(cx, cy, cz);
                    if !self.chunks.contains_key(&c) && shape.touches(c * CHUNK, (c + IVec3::ONE) * CHUNK) {
                        return (EditStatus::RejectedUnloaded, ChangeSet { revision: self.revision, ..Default::default() });
                    }
                }
            }
        }
        self.applied_ops.insert(op_id);
        // What changes, in brush order, read a row at a time and a brick at
        // a time along the row. Bricks the brush covers whole are written as
        // one value afterwards; the cells of the others one by one.
        let whole = if material == AIR { Brick::Empty } else { Brick::Uniform(material) };
        let mut cs = ChangeSet::default();
        // brick segments of rows to write cell by cell (bricks the brush only cuts)
        let mut partial: Vec<(IVec3, u32)> = Vec::new();
        let mut full: Vec<IVec3> = Vec::new();
        let mut flags = BrickFlags::new(lo, hi);
        {
            let map = &self.chunks;
            let (mut at, mut ch) = (IVec3::MAX, None);
            shape.for_each_row(|y, z, x0, x1| {
                let mut x = x0;
                while x < x1 {
                    // one brick's part of the row, inside one chunk
                    let end = x1.min((x.div_euclid(BRICK) + 1) * BRICK);
                    let p0 = IVec3::new(x, y, z);
                    let (c, l0) = split_cell(p0);
                    if c != at {
                        at = c;
                        ch = map.get(&c);
                    }
                    let Some(chunk): Option<&Chunk> = ch else {
                        x = end;
                        continue;
                    };
                    let brick = chunk.brick(brick_slot(l0));
                    let mut changed: Option<(i32, i32)> = None;
                    let mut note = |x: i32| changed = Some(changed.map_or((x, x), |(a, _)| (a, x)));
                    match brick {
                        Brick::Empty | Brick::Uniform(_) => {
                            let old = brick.get(0);
                            if old != material {
                                cs.push_run(p0, (end - x) as u32, old, material);
                                note(x);
                                note(end - 1);
                            }
                        }
                        _ => {
                            let base = cell_index_in_brick(l0);
                            for (k, x) in (x..end).enumerate() {
                                let old = brick.get(base + k);
                                if old != material {
                                    cs.push_run(IVec3::new(x, y, z), 1, old, material);
                                    note(x);
                                }
                            }
                        }
                    }
                    if let Some((a, b)) = changed {
                        let b0 = brick_of(p0);
                        if flags.list(b0, &mut cs.bricks) && shape.covers(b0 * BRICK, (b0 + IVec3::ONE) * BRICK) {
                            *flags.get(b0) |= BrickFlags::COVERED;
                            full.push(b0);
                        }
                        if *flags.get(b0) & BrickFlags::COVERED == 0 {
                            // unchanged cells in between are written with the value they have
                            partial.push((IVec3::new(a, y, z), (b - a + 1) as u32));
                        }
                    }
                    x = end;
                }
            });
        }
        for &b in &full {
            let c = b.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
            let l = b.rem_euclid(IVec3::splat(BRICKS_PER_AXIS));
            if let Some(ch) = self.chunks.get_mut(&c) {
                *ch.brick_mut((l.x + l.y * BRICKS_PER_AXIS + l.z * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize) = whole.clone();
            }
        }
        let mut i = 0;
        while i < partial.len() {
            let c = split_cell(partial[i].0).0;
            let mut j = i + 1;
            while j < partial.len() && split_cell(partial[j].0).0 == c {
                j += 1;
            }
            if let Some(ch) = self.chunks.get_mut(&c) {
                for &(p, n) in &partial[i..j] {
                    let l = split_cell(p).1;
                    ch.brick_mut(brick_slot(l)).fill(cell_index_in_brick(l), n as usize, material, |_, _| {});
                }
            }
            i = j;
        }
        self.finish_write(&mut cs);
        (EditStatus::Accepted, cs)
    }

    /// Transactional multi-material write (cells in unloaded chunks are skipped).
    /// One revision for the whole batch; touched bricks are compacted and marked dirty.
    /// The cells are written in order (a cell listed twice ends with its last value).
    pub fn write_cells(&mut self, cells: &[(IVec3, MaterialId)]) -> ChangeSet {
        self.write_runs(&Self::cell_runs(cells))
    }

    pub(crate) fn cell_runs(cells: &[(IVec3, MaterialId)]) -> Vec<(IVec3, u32, MaterialId)> {
        let mut runs: Vec<(IVec3, u32, MaterialId)> = Vec::new();
        for &(p, m) in cells {
            match runs.last_mut() {
                Some((s, n, v)) if *v == m && *s + IVec3::new(*n as i32, 0, 0) == p => *n += 1,
                _ => runs.push((p, 1, m)),
            }
        }
        runs
    }

    /// [`World::write_cells`] for runs of `len` cells from `start` along +x,
    /// all set to one material.
    pub fn write_runs(&mut self, runs: &[(IVec3, u32, MaterialId)]) -> ChangeSet {
        let (segs, lo, hi) = split_segments(runs);
        // (a hash set lookup per segment was a third of a big write)
        let mut flags = BrickFlags::new(lo, hi);
        let mut cs = ChangeSet::default();
        for (c, r) in group_segments(&segs) {
            if let Some(ch) = self.chunks.get_mut(&c) {
                fill_group(ch, &segs[r], &mut cs, &mut flags);
            }
        }
        self.finish_write(&mut cs);
        cs
    }

    /// What `cells` of brick `b` are of, each material once.
    pub(crate) fn kinds_of(&self, b: IVec3, cells: &[u64; BRICK as usize]) -> impl Iterator<Item = MaterialId> + use<> {
        let cells = self.brick(b).unwrap_or(&Brick::Empty).cells_of(cells);
        crate::bits::kinds(&cells).map(|k| k.0).collect::<smallvec::SmallVec<[MaterialId; 8]>>().into_iter()
    }

    /// What writing `patches` would change, as runs along x in z, y, x order.
    /// Each brick is there once, and they are in that order themselves.
    pub fn changed_by(&self, patches: &[Patch]) -> Vec<CellRun> {
        debug_assert!(patches.is_sorted_by_key(|p| (p.brick.z, p.brick.y, p.brick.x)));
        let layers: Vec<&[Patch]> = patches.chunk_by(|a, b| a.brick.z == b.brick.z).collect();
        let runs_in = |layer: &&[Patch]| {
            let bricks: Vec<Option<&Brick>> = layer.iter().map(|p| self.brick(p.brick)).collect();
            let mut out = ChangeSet::default();
            for z in 0..BRICK {
                let mut from = 0;
                for row in layer.chunk_by(|a, b| a.brick.y == b.brick.y) {
                    let bricks = &bricks[from..from + row.len()];
                    from += row.len();
                    for y in 0..BRICK {
                        for (p, brick) in row.iter().zip(bricks) {
                            let mut bits = p.cells[z as usize] >> (8 * y) & 0xFF;
                            let Some(brick) = brick.filter(|_| bits != 0) else { continue };
                            let start = p.brick * BRICK + IVec3::new(0, y, z);
                            let base = ((z * BRICK + y) * BRICK) as usize;
                            while bits != 0 {
                                let x = bits.trailing_zeros();
                                let old = brick.get(base + x as usize);
                                let mut n = (bits >> x).trailing_ones();
                                if brick.is_mixed() {
                                    n = (1..n).find(|k| brick.get(base + (x + k) as usize) != old).unwrap_or(n);
                                }
                                bits &= !(((1 << n) - 1) << x);
                                if old != p.material {
                                    out.push_run(start + IVec3::X * x as i32, n, old, p.material);
                                }
                            }
                        }
                    }
                }
            }
            Arc::unwrap_or_clone(out.runs)
        };
        crate::crew::share(&layers, runs_in).concat()
    }

    /// [`World::write_runs`] for cells that come by the brick (see
    /// [`World::changed_by`]).
    pub fn write_bricks(&mut self, patches: Vec<Patch>) -> ChangeSet {
        let runs = self.changed_by(&patches);
        self.write_told(patches, runs)
    }

    /// Write patches that change the cells `runs`, and tell all of them.
    fn write_told(&mut self, patches: Vec<Patch>, runs: Vec<CellRun>) -> ChangeSet {
        let mut cs = self.apply_patches(PreparedPatches::new(patches, Told::All));
        debug_assert_eq!(cs.cells_changed, runs.iter().map(|r| r.len as usize).sum::<usize>());
        cs.runs = runs.into();
        cs.swaps.get_or_insert_default();
        cs
    }

    /// [`World::write_patches`] with a record of every cell that changes.
    /// The patches of a brick follow one another.
    pub(crate) fn write_over(&mut self, patches: Vec<Patch>) -> ChangeSet {
        let bricks: Vec<&[Patch]> = patches.chunk_by(|a, b| a.brick == b.brick).collect();
        let found = crate::crew::batches(&bricks, |some| {
            let mut out = ChangeSet::default();
            for of in some {
                let at = of[0].brick;
                let Some(brick) = self.brick(at) else { continue };
                let old = brick.cells_of(&[u64::MAX; BRICK as usize]);
                let mut new = old;
                for p in *of {
                    for (row, mut bits) in new.chunks_exact_mut(64).zip(p.cells) {
                        while bits != 0 {
                            row[bits.trailing_zeros() as usize] = p.material;
                            bits &= bits - 1;
                        }
                    }
                }
                let rows = old.as_chunks::<{ BRICK as usize }>().0.iter().zip(new.as_chunks::<{ BRICK as usize }>().0);
                for (i, (old, new)) in rows.enumerate().filter(|(_, (old, new))| old != new) {
                    let start = at * BRICK + IVec3::new(0, i as i32 % BRICK, i as i32 / BRICK);
                    let mut x = 0;
                    while x < BRICK as usize {
                        let n = (x..BRICK as usize).take_while(|&k| (old[k], new[k]) == (old[x], new[x])).count();
                        if old[x] != new[x] {
                            out.push_run(start + IVec3::X * x as i32, n as u32, old[x], new[x]);
                        }
                        x += n;
                    }
                }
            }
            Arc::unwrap_or_clone(out.runs)
        });
        self.write_told(patches, found.concat())
    }

    /// Patches of air over the cells of `cast` that still are of what it
    /// made them.
    pub(crate) fn left_of(&self, cast: &crate::cast::Cast) -> Vec<Patch> {
        let left = crate::crew::batches(cast.parts(), |some| {
            let of = |&(at, i): &(IVec3, u32)| {
                let (own, there) = (&cast.forms()[i as usize].cells, self.brick(at)?);
                let all = [u64::MAX; BRICK as usize];
                let (a, b) = (own.cells_of(&all), there.cells_of(&all));
                let mut cells = [0u64; BRICK as usize];
                a.iter().zip(&b).enumerate().filter(|(_, (a, b))| a == b && **a != AIR).for_each(|(i, _)| cells[i / 64] |= 1 << (i % 64));
                crate::bits::any(&cells).then_some(Patch { brick: at, cells, material: AIR })
            };
            some.iter().filter_map(of).collect::<Vec<_>>()
        });
        left.concat()
    }

    /// Write cells that come by the brick, as those of the water do: each
    /// patch all set to its material, those of one brick in their order. The
    /// record of it tells which changed where something solid came or went
    /// ([`ChangeSet::tells_cells`]).
    pub fn write_patches(&mut self, patches: Vec<Patch>) -> ChangeSet {
        self.apply_patches(PreparedPatches::new(patches, Told::Solid))
    }

    /// The work of [`World::write_patches`] done ahead on a snapshot of this
    /// world, on another thread.
    pub(crate) fn prepare_patches(&self, patches: Vec<Patch>, told: Told) -> PreparedPatches {
        self.paint(PreparedPatches::new(patches, told))
    }

    /// Make the chunks of `p`.
    fn paint(&self, mut p: PreparedPatches) -> PreparedPatches {
        let mut from = 0;
        let places = p.patches.chunk_by(|a, b| a.place().0 == b.place().0).map(|of| {
            from += of.len();
            (of[0].place().0, from - of.len()..from)
        });
        let places: Vec<_> = places.collect();
        p.chunks = crate::crew::survey(|| (), &places, |_, (at, of)| self.repaint(*at, of.clone(), &p.patches, p.told));
        p.list();
        p
    }

    /// Paint the patches `of` chunk `at`.
    fn repaint(&self, at: IVec3, of: std::ops::Range<usize>, patches: &[Patch], told: Told) -> Repainted {
        let mut out = Repainted { at, patches: of.clone(), base: self.chunks.shared(&at).cloned(), now: None, slots: 0, cells: 0, swaps: vec![] };
        let Some(chunk) = &out.base else { return out };
        for of in patches[of].chunk_by(|a, b| a.brick == b.brick) {
            let slot = of[0].place().1;
            if let Some((brick, n, swaps)) = patched(of[0].brick, chunk.brick(slot), of, told) {
                let now = out.now.get_or_insert_with(|| Arc::new(Chunk::clone(chunk)));
                Arc::get_mut(now).expect("nobody else has it yet").put_brick(slot, brick);
                out.slots |= 1 << slot;
                out.cells += n;
                out.swaps.extend(swaps);
            }
        }
        out
    }

    /// Write what [`World::prepare_patches`] worked out: the new chunks take
    /// the places of the old ones. Those that are not what they were painted
    /// on any more are painted now.
    pub(crate) fn apply_patches(&mut self, mut p: PreparedPatches) -> ChangeSet {
        if p.chunks.is_empty() {
            p = self.paint(p);
        }
        let is_late = |c: &Repainted| self.chunks.shared(&c.at).map(Arc::as_ptr) != c.base.as_ref().map(Arc::as_ptr);
        let late: Vec<usize> = (0..p.chunks.len()).filter(|&i| is_late(&p.chunks[i])).collect();
        if !late.is_empty() {
            let anew = crate::crew::survey(|| (), &late, |_, &i| self.repaint(p.chunks[i].at, p.chunks[i].patches.clone(), &p.patches, p.told));
            late.into_iter().zip(anew).for_each(|(i, c)| p.chunks[i] = c);
            p.list();
        }
        let mut cs = ChangeSet { revision: self.revision, bricks: std::mem::take(&mut p.bricks), ..ChangeSet::default() };
        if cs.bricks.is_empty() {
            return cs;
        }
        if !p.swaps.is_empty() {
            cs.swaps = Some(std::mem::take(&mut p.swaps).into());
        }
        self.revision += 1;
        cs.revision = self.revision;
        for c in &mut p.chunks {
            let Some(mut now) = c.now.take() else { continue };
            Arc::get_mut(&mut now).expect("nobody else has it yet").revision = self.revision;
            self.chunks.insert_shared(c.at, now);
            *self.dirty_bricks.entry(c.at).or_default() |= c.slots;
            cs.cells_changed += c.cells;
            cs.chunks.push(c.at);
        }
        if p.chunks.len() > FEW_CHUNKS {
            // (it takes a while to let go of all that was there)
            crate::crew::spawn(move || drop(p));
        }
        cs
    }

    /// One revision for the changed cells: revise the chunks, compact and
    /// mark the bricks, and put the record's lists in order.
    fn finish_write(&mut self, cs: &mut ChangeSet) {
        if cs.runs.is_empty() {
            cs.revision = self.revision;
            return;
        }
        self.revision += 1;
        cs.revision = self.revision;
        cs.cells_changed = cs.runs.iter().map(|r| r.len as usize).sum();
        cs.bricks.sort_unstable_by_key(|b| b.to_array());
        let mut dirty: Vec<([i32; 3], u64)> = vec![];
        // (the bricks of a chunk mostly follow one another)
        for bricks in cs.bricks.chunk_by(|a, b| a.div_euclid(IVec3::splat(BRICKS_PER_AXIS)) == b.div_euclid(IVec3::splat(BRICKS_PER_AXIS))) {
            let c = bricks[0].div_euclid(IVec3::splat(BRICKS_PER_AXIS));
            let chunk = self.chunks.get_mut(&c).expect("a chunk just written");
            chunk.revision = self.revision;
            let slots = bricks.iter().map(|b| brick_slot(b.rem_euclid(IVec3::splat(BRICKS_PER_AXIS)) * BRICK));
            let slots = slots.inspect(|&slot| chunk.compact_slot(slot));
            dirty.push((c.to_array(), slots.fold(0, |all, slot| all | 1u64 << slot)));
        }
        for &(c, slots) in &dirty {
            *self.dirty_bricks.entry(IVec3::from(c)).or_default() |= slots;
        }
        dirty.sort_unstable();
        dirty.dedup_by_key(|d| d.0);
        cs.chunks = dirty.into_iter().map(|d| IVec3::from(d.0)).collect();
    }

    /// Was this operation id already applied?
    pub fn is_applied(&self, op_id: u64) -> bool {
        self.applied_ops.contains(&op_id)
    }

    /// Register an operation id; false if it was already applied (idempotency).
    pub fn claim_op(&mut self, op_id: u64) -> bool {
        self.applied_ops.insert(op_id)
    }

    pub fn is_loaded(&self, p: IVec3) -> bool {
        self.chunks.contains_key(&split_cell(p).0)
    }

    /// Is brick `b`, in no loaded chunk, open sky: is there loaded land below
    /// it? A column is loaded up to a little over what stands on it.
    pub fn open_sky(&self, b: IVec3) -> bool {
        let c = b.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
        (1..=64).any(|k| self.chunks.contains_key(&(c - IVec3::Y * k)))
    }

    /// Is brick `b`, in no loaded chunk, under loaded land: solid ground? A
    /// column is loaded down to a little under where the ground is open.
    pub fn underground(&self, b: IVec3) -> bool {
        let c = b.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
        (1..=64).any(|k| self.chunks.contains_key(&(c + IVec3::Y * k)))
    }

    /// Counts of the chunks and bricks and their memory, on all
    /// cores.
    pub fn stats(&self) -> WorldStats {
        self.stats_with(true)
    }

    /// [`World::stats`] without [`WorldStats::distinct_hist`] (left empty),
    /// which reads every cell of the mixed bricks: a few milliseconds.
    pub fn quick_stats(&self) -> WorldStats {
        self.stats_with(false)
    }

    fn stats_with(&self, distinct: bool) -> WorldStats {
        let chunks: Vec<&Chunk> = self.chunks.values().collect();
        let parts: Vec<&[&Chunk]> = chunks.chunks(STATS_AT_ONCE).collect();
        let mut s = WorldStats { chunks: self.chunks.len(), ..Default::default() };
        for p in crate::crew::map(&parts, |list| Self::stats_of(list, distinct)) {
            s.empty_bricks += p.empty_bricks;
            s.uniform_bricks += p.uniform_bricks;
            s.mixed_bricks += p.mixed_bricks;
            s.heap_bytes += p.heap_bytes;
            s.table_bytes += p.table_bytes;
            s.expanded_chunks += p.expanded_chunks;
            for (a, b) in s.distinct_hist.iter_mut().zip(p.distinct_hist) {
                *a += b;
            }
        }
        s
    }

    fn stats_of(chunks: &[&Chunk], distinct: bool) -> WorldStats {
        let mut s = WorldStats::default();
        let mut seen: Vec<MaterialId> = Vec::new();
        for ch in chunks {
            s.table_bytes += std::mem::size_of::<Chunk>() + ch.stored() * std::mem::size_of::<Brick>();
            if !ch.is_collapsed() {
                s.expanded_chunks += 1;
            }
            for b in ch.bricks() {
                match b {
                    Brick::Empty => s.empty_bricks += 1,
                    Brick::Uniform(_) => s.uniform_bricks += 1,
                    Brick::Mixed(_) | Brick::Packed(_) => {
                        s.mixed_bricks += 1;
                        if !distinct {
                            s.heap_bytes += b.heap_bytes();
                            continue;
                        }
                        seen.clear();
                        for i in 0..CELLS_PER_BRICK {
                            let v = b.get(i);
                            if !seen.contains(&v) {
                                seen.push(v);
                            }
                        }
                        s.distinct_hist[seen.len().min(17)] += 1;
                    }
                }
                s.heap_bytes += b.heap_bytes();
            }
        }
        s
    }

    /// FNV-style hash of all cells, the same however the world was built and
    /// its bricks are stored.
    pub fn content_hash(&self) -> u64 {
        const START: u64 = 0xcbf29ce484222325;
        let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x100000001b3);
        let mut keys: Vec<IVec3> = self.chunks.keys().collect();
        keys.sort_by_key(|c| (c.x, c.y, c.z));
        let chunks = crate::crew::map(&keys, |c| {
            self.chunks[c].bricks().fold(START, |h, b| {
                let first = b.get(0);
                if matches!(b, Brick::Empty | Brick::Uniform(_)) || (1..CELLS_PER_BRICK).all(|i| b.get(i) == first) {
                    mix(h, 1 << 16 | u64::from(first))
                } else {
                    (0..CELLS_PER_BRICK).fold(h, |h, i| mix(h, u64::from(b.get(i))))
                }
            })
        });
        keys.iter().zip(chunks).fold(START, |h, (c, chunk)| [c.x as u64, c.y as u64, c.z as u64, chunk].into_iter().fold(h, mix))
    }

    /// Count solid cells per material (mass accounting).
    pub fn material_counts(&self) -> HashMap<MaterialId, u64> {
        let mut m = HashMap::new();
        for ch in self.chunks.values() {
            for b in ch.bricks() {
                match b {
                    Brick::Empty => {}
                    Brick::Uniform(id) => *m.entry(*id).or_insert(0) += CELLS_PER_BRICK as u64,
                    Brick::Mixed(_) | Brick::Packed(_) => {
                        for i in 0..CELLS_PER_BRICK {
                            let v = b.get(i);
                            if v != AIR {
                                *m.entry(v).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
        m
    }
}

#[derive(Debug, Default, Clone)]
pub struct WorldStats {
    pub chunks: usize,
    pub empty_bricks: usize,
    pub uniform_bricks: usize,
    pub mixed_bricks: usize,
    pub heap_bytes: usize,
    /// Chunk records + brick tables (collapsed chunks have none).
    pub table_bytes: usize,
    /// Chunks that keep a 64-brick table.
    pub expanded_chunks: usize,
    /// Histogram of distinct materials per mixed brick (index = count, capped at 16+).
    pub distinct_hist: [usize; 18],
}

/// The land as somebody sees it who looks at cells next to each other.
pub(crate) struct Near<'a> {
    world: &'a World,
    brick: Option<(IVec3, Option<&'a Brick>)>,
}

impl<'a> Near<'a> {
    pub(crate) fn new(world: &'a World) -> Self {
        Self { world, brick: None }
    }

    pub(crate) fn material(&mut self, c: IVec3) -> MaterialId {
        // (a shift: dividing is most of what this would take)
        const SHIFT: i32 = BRICK.trailing_zeros() as i32;
        let b = c >> SHIFT;
        let brick = match self.brick {
            Some((at, brick)) if at == b => brick,
            _ => self.brick.insert((b, self.world.brick(b))).1,
        };
        let p = c & (BRICK - 1);
        brick.map_or(AIR, |b| b.get((p.x + BRICK * (p.y + BRICK * p.z)) as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is loaded under a chunk is found as by going over every chunk,
    /// however far down it is, and after chunks were taken out again.
    #[test]
    fn what_is_loaded_under_a_chunk_is_found_in_its_column() {
        let mut rng = crate::rng::Rng::new(9);
        let mut place = |high: i32| IVec3::new(rng.range_i32(-3, 3), rng.range_i32(-high, high), rng.range_i32(-3, 3));
        let mut world = World::new();
        assert!(!world.loaded_under(IVec3::ZERO));
        for round in 0..60 {
            let c = place(40);
            if round % 3 == 2 {
                let c = world.chunk_coords().min_by_key(|k| (*k - c).length_squared()).unwrap();
                world.unload_chunk(c);
            } else {
                world.insert_chunk(c, Chunk::default());
            }
            for _ in 0..40 {
                let c = place(90);
                let under = world.chunk_coords().any(|k| (k.x, k.z) == (c.x, c.z) && k.y < c.y);
                assert_eq!((world.loaded_under(c), world.snapshot().loaded_under(c)), (under, under), "{c} in round {round}");
            }
        }
    }

    /// Many bricks at once become what they are elsewhere as they do one by
    /// one, in whatever order they come, and the others stay.
    #[test]
    fn bricks_follow_another_world_together_as_one_by_one() {
        use crate::material::ids::{PLANKS, STONE};
        let mut rng = crate::rng::Rng::new(4);
        let mut world = World::with_chunks(IVec3::new(6, 2, 6));
        world.fill_box(IVec3::ZERO, IVec3::new(192, 30, 192), STONE);
        world.compact_all();
        let (mut one, mut all) = (world.snapshot(), world.snapshot());
        for round in 0..40 {
            let mut at = |side: i32| IVec3::new(rng.range_i32(-20, side), rng.range_i32(-20, side), rng.range_i32(-20, side));
            let lo = at(190);
            world.apply_edit(round as u64 + 1, EditShape::Box { min: lo, max: lo + at(90).max(IVec3::ONE) }, [AIR, PLANKS, STONE][round % 3]);
            // (some of what is asked for has not changed, or is in no chunk)
            let mut bricks: Vec<IVec3> = (0..600).map(|_| at(200).div_euclid(IVec3::splat(BRICK)) + IVec3::new(0, round as i32 % 3, 0)).collect();
            bricks.extend(world.drain_dirty_bricks());
            let mut changed: Vec<IVec3> = vec![];
            for &b in &bricks {
                if one.put_brick(b, world.brick(b).cloned().unwrap_or(Brick::Empty)) {
                    changed.push(b);
                }
            }
            changed.sort_unstable_by_key(|b| brick_order(*b));
            assert_eq!(all.follow_bricks(&world, &bricks), changed, "round {round}");
            assert_eq!(all.content_hash(), one.content_hash(), "round {round}");
            assert_eq!(all.content_hash(), world.content_hash(), "round {round}");
        }
    }

    /// A box with water in it is never said to have none, whatever was
    /// written, taken out, copied or unloaded before it was asked.
    #[test]
    fn a_box_with_water_may_be_wet() {
        let mut w = World::with_chunks(IVec3::new(6, 6, 6));
        let mut rng = crate::rng::Rng::new(9);
        let side = 6 * CHUNK;
        let mut wet: Vec<IVec3> = vec![];
        let (mut dry, mut asked) = (0, 0);
        for round in 0..60 {
            let mut at = || IVec3::new(rng.range_i32(0, side), rng.range_i32(0, side), rng.range_i32(0, side));
            let (p, a, b) = (at(), at(), at());
            let old = w.snapshot();
            match round % 5 {
                0 if !wet.is_empty() => {
                    let gone = wet.swap_remove(round % wet.len());
                    w.write_cells(&[(gone, AIR)]);
                    assert!(old.may_be_wet(gone, gone), "the copy still has it");
                }
                1 => _ = w.write_cells(&[(p, crate::material::ids::STONE)]),
                _ => {
                    w.write_cells(&[(p, crate::material::ids::WATER)]);
                    wet.push(p);
                }
            }
            wet.retain(|&p| w.material(p) == crate::material::ids::WATER);
            for (lo, hi) in [(a.min(b), a.max(b)), (a, a + 3), (p, p), (p - 20, p - 9)] {
                let is = wet.iter().any(|q| q.cmpge(lo).all() && q.cmple(hi).all());
                let may = w.may_be_wet(lo, hi);
                assert!(may || !is, "round {round}: {lo} to {hi}");
                asked += 1;
                dry += usize::from(!may);
            }
        }
        assert!(4 * dry > asked, "{dry} of {asked} are known to be dry");
        assert!(!World::with_chunks(IVec3::ONE).may_be_wet(IVec3::splat(-500), IVec3::splat(500)));
    }

    #[test]
    fn a_filled_box_is_the_box_filled_cell_by_cell() {
        let (mut fast, mut slow) = (World::new(), World::new());
        let boxes = [([-40, -3, 5], [70, 45, 80], 3), ([0, 0, 0], [32, 32, 32], AIR), ([-7, 8, 16], [9, 16, 24], 5), ([3, 3, 3], [3, 9, 9], 4)];
        for (lo, hi, m) in boxes {
            let (lo, hi) = (IVec3::from(lo), IVec3::from(hi));
            fast.fill_box(lo, hi, m);
            for (z, y, x) in (lo.z..hi.z).flat_map(|z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| (z, y, x)))) {
                slow.set_raw(IVec3::new(x, y, z), m);
            }
        }
        fast.compact_all();
        slow.compact_all();
        for (z, y, x) in (-48..96).flat_map(|z| (-16..64).flat_map(move |y| (-48..96).map(move |x| (z, y, x)))) {
            let p = IVec3::new(x, y, z);
            assert_eq!((fast.is_loaded(p), fast.material(p)), (slow.is_loaded(p), slow.material(p)), "{p}");
        }
    }

    #[test]
    fn compact_preserves_all_slots_and_chooses_the_first_modal_fill() {
        for len in [0, 1, 9, 31, 32, 33, 63, 64] {
            let mut chunk = Chunk::uniform(2);
            for i in 0..len {
                *chunk.brick_mut((i * 13) % 64) = match i % 6 {
                    0 => Brick::Empty,
                    1 | 2 => Brick::Uniform(1001),
                    3 => Brick::Uniform(2),
                    4 => Brick::Mixed(Box::new([1001; CELLS_PER_BRICK])),
                    _ => {
                        let mut b = Brick::Empty;
                        b.set(57, 10);
                        b
                    }
                };
            }
            let mut expected: Vec<_> = chunk.bricks().cloned().collect();
            for b in &mut expected {
                b.compact();
            }
            let fill = expected
                .iter()
                .rev()
                .filter(|b| matches!(b, Brick::Empty | Brick::Uniform(_)))
                .max_by_key(|b| expected.iter().filter(|v| v == b).count())
                .unwrap();
            for _ in 0..2 {
                chunk.compact();
                assert_eq!(chunk.fill, *fill);
                assert_eq!(chunk.stored(), expected.iter().filter(|v| *v != fill).count());
                assert!(chunk.bricks().eq(expected.iter()));
            }
        }
    }

    #[test]
    fn a_write_after_a_snapshot_copies_only_what_it_touches() {
        let mut w = World::new();
        let all: Vec<IVec3> = (0..20 * 20 * 20).map(|i| IVec3::new(i % 20, i / 20 % 20, i / 400) - 7).collect();
        all.iter().for_each(|&c| _ = w.ensure_chunk(c));
        let (a, b, gone) = (IVec3::new(-1, 2, 3), IVec3::new(-2, 2, 3), IVec3::new(5, -6, 0));
        let old = w.snapshot();
        assert!(Arc::ptr_eq(&w.chunks.shards, &old.chunks.shards));
        w.set_raw(a * CHUNK, 1);
        assert_eq!((old.material(a * CHUNK), w.material(a * CHUNK)), (AIR, 1));
        // the chunk itself, the block and the table it is in
        let shared = |c: IVec3| Arc::ptr_eq(old.chunks.shared(&c).unwrap(), w.chunks.shared(&c).unwrap());
        assert!(all.iter().all(|&c| shared(c) == (c != a)));
        let apart = old.chunks.shards.iter().zip(w.chunks.shards.iter()).filter(|(a, b)| !Arc::ptr_eq(a, b));
        let blocks = apart.map(|(a, b)| a.iter().filter(|(k, v)| !Arc::ptr_eq(v, &b[k])).count());
        assert_eq!(blocks.collect::<Vec<_>>(), [1]);

        w.chunks.remove(&gone);
        assert!(old.chunks.contains_key(&gone) && !w.chunks.contains_key(&gone));
        assert_eq!((old.chunks.len(), w.chunks.len()), (all.len(), all.len() - 1));
        let sorted = |w: &World| {
            let mut at: Vec<_> = w.chunk_coords().map(|c| c.to_array()).collect();
            at.sort_unstable();
            at
        };
        let mut left: Vec<_> = all.iter().map(|c| c.to_array()).collect();
        left.sort_unstable();
        assert_eq!(sorted(&old), left);
        left.retain(|c| *c != gone.to_array());
        assert_eq!(sorted(&w), left);
        w.chunks.retain(|c, _| *c == a || *c == b);
        assert_eq!((sorted(&w), w.chunks.len()), (vec![b.to_array(), a.to_array()], 2));
        assert_eq!(old.chunks.len(), all.len());
    }

    fn loaded_world(min: IVec3, max: IVec3) -> World {
        let mut w = World::new();
        for z in min.z..=max.z {
            for y in min.y..=max.y {
                for x in min.x..=max.x {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        w
    }

    /// Addressing round trip on boundary values on every axis.
    #[test]
    fn addressing_round_trip() {
        let vals = [-33, -32, -1, 0, 31, 32, 33];
        for &x in &vals {
            for &y in &vals {
                for &z in &vals {
                    let p = IVec3::new(x, y, z);
                    let (c, l) = split_cell(p);
                    assert!(l.min_element() >= 0 && l.max_element() < CHUNK);
                    assert_eq!(join_cell(c, l), p);
                }
            }
        }
        assert_eq!(split_cell(IVec3::new(-1, 0, 0)), (IVec3::new(-1, 0, 0), IVec3::new(31, 0, 0)));
        assert_eq!(split_cell(IVec3::new(-32, 0, 0)).0.x, -1);
        assert_eq!(split_cell(IVec3::new(-33, 0, 0)).0.x, -2);
    }

    /// 10k random add/remove commands vs dense reference grid.
    #[test]
    fn matches_dense_reference() {
        let mut w = loaded_world(IVec3::splat(-2), IVec3::splat(1));
        let n = 128usize; // reference covers [-64, 64)
        let mut dense = vec![0u16; n * n * n];
        let idx = |p: IVec3| ((p.x + 64) as usize) + ((p.y + 64) as usize) * n + ((p.z + 64) as usize) * n * n;
        let mut rng = crate::rng::Rng::new(1234);
        for op in 0..10_000u64 {
            let p = IVec3::new(rng.range_i32(-64, 64), rng.range_i32(-64, 64), rng.range_i32(-64, 64));
            let m = if rng.next_u32().is_multiple_of(3) { AIR } else { 1 + (rng.next_u32() % 5) as u16 };
            w.apply_edit(op, EditShape::Cell(p), m);
            dense[idx(p)] = m;
        }
        for z in -64..64 {
            for y in -64..64 {
                for x in -64..64 {
                    let p = IVec3::new(x, y, z);
                    assert_eq!(w.material(p), dense[idx(p)], "mismatch at {p}");
                }
            }
        }
    }

    /// The brick-wise brush gives the same world and the same change record
    /// as writing its cells one by one, over mixed, packed, uniform and empty
    /// bricks, for boxes and spheres that cut and cover bricks and chunks.
    #[test]
    fn brick_brush_matches_cell_writes() {
        use crate::material::ids::*;
        let shapes = [
            (EditShape::Box { min: IVec3::new(-20, 3, -9), max: IVec3::new(37, 40, 25) }, AIR),
            (EditShape::Box { min: IVec3::new(-16, 8, -8), max: IVec3::new(32, 24, 16) }, STONE),
            (EditShape::Sphere { center: IVec3::new(5, 20, 3), radius: 17.5 }, AIR),
            (EditShape::Sphere { center: IVec3::new(-7, 33, 11), radius: 12.0 }, PLANKS),
            (EditShape::Sphere { center: IVec3::new(0, 30, 0), radius: 0.5 }, AIR),
            (EditShape::Cell(IVec3::new(-1, 31, -1)), GLOW),
            (EditShape::Box { min: IVec3::new(-32, 0, -32), max: IVec3::new(64, 64, 64) }, AIR),
        ];
        let base = || {
            let mut w = loaded_world(IVec3::new(-1, 0, -1), IVec3::new(1, 1, 1));
            // ground with a few mixed bricks and a packed (compacted) region
            w.write_cells(
                &(-32..64)
                    .flat_map(|x| (-32..64).map(move |z| (x, z)))
                    .flat_map(|(x, z)| {
                        let h = 10 + (x * 7 + z * 3i32).rem_euclid(9);
                        (0..h).map(move |y| (IVec3::new(x, y, z), if (x + y + z) % 5 == 0 { DIRT } else { STONE }))
                    })
                    .collect::<Vec<_>>(),
            );
            w.write_cells(&(0..16).map(|k| (IVec3::new(k, 25 + k % 3, -k), LOG)).collect::<Vec<_>>());
            w
        };
        let (mut a, mut b) = (base(), base());
        for (k, &(shape, m)) in shapes.iter().enumerate() {
            let (sa, ca) = a.apply_edit(10 + k as u64, shape, m);
            assert_eq!(sa, EditStatus::Accepted);
            let cells: Vec<(IVec3, MaterialId)> = shape.cells().into_iter().map(|p| (p, m)).collect();
            let cb = b.write_cells(&cells);
            assert!(ca.cells().eq(cb.cells()), "shape {k}");
            assert_eq!((ca.revision, ca.cells_changed), (cb.revision, cb.cells_changed), "shape {k}");
            assert_eq!((&ca.bricks, &ca.chunks), (&cb.bricks, &cb.chunks), "shape {k}");
            assert_eq!(a.content_hash(), b.content_hash(), "shape {k}");
            for c in a.chunk_coords().collect::<Vec<_>>() {
                let (x, y) = (a.chunk(c).unwrap(), b.chunk(c).unwrap());
                assert!(x.bricks().eq(y.bricks()), "shape {k}, chunk {c}: same storage form");
                assert_eq!(x.revision, y.revision);
            }
            assert_eq!(a.drain_dirty_bricks(), b.drain_dirty_bricks());
        }
    }

    /// `write_cells` (runs inside a brick share one lookup) gives the same
    /// record and world as setting the cells one at a time: rows, scattered
    /// cells, repeats, no-op writes, chunk faces and an unloaded chunk.
    #[test]
    fn batched_writes_match_single_cells() {
        use crate::material::ids::*;
        let mut rng = crate::rng::Rng::new(3);
        let mut list: Vec<(IVec3, MaterialId)> = vec![];
        for y in 0..12 {
            for z in -6..6 {
                for x in -20..44 {
                    list.push((IVec3::new(x, y, z), if (x + z) % 7 == 0 { DIRT } else { STONE }));
                }
            }
        }
        for _ in 0..3000 {
            let p = IVec3::new(rng.range_i32(-40, 70), rng.range_i32(-2, 40), rng.range_i32(-40, 40));
            list.push((p, [AIR, STONE, LOG, AIR][rng.range_i32(0, 4) as usize]));
        }
        // a run that crosses bricks and chunks, then the same cells again
        let row: Vec<(IVec3, MaterialId)> = (-17..50).map(|x| (IVec3::new(x, 31, 31), PLANKS)).collect();
        list.extend(&row);
        list.extend(&row);
        let mut w = loaded_world(IVec3::new(-2, 0, -2), IVec3::new(1, 1, 1));
        let mut r = loaded_world(IVec3::new(-2, 0, -2), IVec3::new(1, 1, 1));
        let cs = w.write_cells(&list);
        let mut want = vec![];
        for &(p, m) in &list {
            let (c, l) = split_cell(p);
            let Some(ch): Option<&mut Chunk> = r.chunks.get_mut(&c) else { continue };
            let old = ch.set(l, m);
            if old != m {
                want.push((p, old, m));
            }
        }
        assert_eq!(cs.cells().collect::<Vec<_>>(), want);
        let key = |v: IVec3| (v.x, v.y, v.z);
        let mut bricks: Vec<_> = want.iter().map(|c| key(brick_of(c.0))).collect();
        let mut chunks: Vec<_> = want.iter().map(|c| key(split_cell(c.0).0)).collect();
        bricks.sort_unstable();
        bricks.dedup();
        chunks.sort_unstable();
        chunks.dedup();
        let as_vec = |v: Vec<(i32, i32, i32)>| v.into_iter().map(|(x, y, z)| IVec3::new(x, y, z)).collect::<Vec<_>>();
        assert_eq!(cs.bricks, as_vec(bricks));
        assert_eq!(cs.chunks, as_vec(chunks));
        for c in w.chunk_coords().collect::<Vec<_>>() {
            for i in 0..CHUNK * CHUNK * CHUNK {
                let l = IVec3::new(i % CHUNK, (i / CHUNK) % CHUNK, i / (CHUNK * CHUNK));
                assert_eq!(w.chunk(c).unwrap().get(l), r.chunk(c).unwrap().get(l));
            }
        }
    }

    /// A sphere whose bounds reach an unloaded chunk but whose cells do not
    /// is accepted; one cell further and it is refused.
    #[test]
    fn sphere_bounds_into_unloaded_chunk() {
        let mut w = loaded_world(IVec3::ZERO, IVec3::ZERO);
        let (st, _) = w.apply_edit(1, EditShape::Sphere { center: IVec3::new(16, 16, 16), radius: 15.5 }, 1);
        assert_eq!(st, EditStatus::Accepted);
        let (st, _) = w.apply_edit(2, EditShape::Sphere { center: IVec3::new(16, 16, 16), radius: 16.0 }, 1);
        assert_eq!(st, EditStatus::RejectedUnloaded);
    }

    /// Add then remove a single cell returns storage to baseline.
    #[test]
    fn compaction_returns_to_baseline() {
        let mut w = loaded_world(IVec3::ZERO, IVec3::ZERO);
        let base = w.stats();
        let (_, cs) = w.apply_edit(1, EditShape::Cell(IVec3::new(5, 5, 5)), 3);
        assert_eq!(cs.cells_changed, 1);
        assert_eq!(w.stats().mixed_bricks, 1);
        w.apply_edit(2, EditShape::Cell(IVec3::new(5, 5, 5)), AIR);
        let s = w.stats();
        assert_eq!(s.mixed_bricks, base.mixed_bricks);
        assert_eq!(s.heap_bytes, base.heap_bytes);
    }

    /// However it is written, a record tells of all that is solid which cells
    /// came and which went. (Heaped earth and snow were written like water:
    /// nothing that stood or lay there was told, and a clod fell through the
    /// new ground on to the old.)
    #[test]
    fn a_record_tells_of_all_that_is_solid() {
        use crate::material::ids::WATER;
        let mut rng = crate::rng::Rng::new(11);
        let (solid, mut told) = (|w: &World, p| blocks_ray(w.material(p)), 0);
        for round in 0..40 {
            let mut w = loaded_world(IVec3::ZERO, IVec3::ZERO);
            w.apply_edit(1, EditShape::Sphere { center: IVec3::splat(16), radius: 11.0 }, 3);
            w.fill_box(IVec3::ZERO, IVec3::new(32, 5, 32), WATER);
            let patches: Vec<Patch> = (0..12)
                .map(|_| {
                    let brick = IVec3::from_array(std::array::from_fn(|_| rng.next_u32() as i32 & 3));
                    let some = std::array::from_fn(|_| rng.next_u64() & rng.next_u64());
                    let cells = if rng.next_u32() & 3 == 0 { crate::bits::ALL } else { some };
                    Patch { brick, cells, material: [AIR, WATER, 5, 7][rng.next_u32() as usize & 3] }
                })
                .collect();
            let was = w.snapshot();
            // (written at once, and worked out ahead)
            let ahead = (round % 2 == 0).then(|| was.prepare_patches(patches.clone(), Told::Solid));
            let cs = ahead.map(|p| w.apply_patches(p)).unwrap_or_else(|| w.write_patches(patches));
            let swaps = cs.swaps.as_deref().map(Vec::as_slice).unwrap_or_default();
            for s in swaps {
                for c in crate::bits::cells(s.cells) {
                    let p = s.brick * BRICK + c;
                    assert_eq!((was.material(p), w.material(p)), (s.old, s.new), "round {round}, {p}");
                }
            }
            let all = (0..32 * 32 * 32).map(|i| IVec3::new(i % 32, i / 32 % 32, i / 1024));
            for p in all.filter(|&p| solid(&was, p) != solid(&w, p)) {
                let of = |s: &&Swap| s.brick == brick_of(p) && crate::bits::cells(s.cells).any(|c| s.brick * BRICK + c == p);
                assert_eq!(swaps.iter().filter(of).count(), 1, "round {round}, {p}");
                told += 1;
            }
        }
        assert!(told > 10_000, "{told} cells");
        // (and of water nothing)
        let mut w = loaded_world(IVec3::ZERO, IVec3::ZERO);
        let cs = w.write_patches(vec![Patch { brick: IVec3::ZERO, cells: crate::bits::ALL, material: WATER }]);
        assert!(cs.cells_changed == 512 && !cs.tells_cells());
    }

    /// Patches change the cells, and make the record, that the same cells
    /// written run by run do, over ground, water and chunk borders alike.
    #[test]
    fn patches_match_write_runs() {
        let make = || {
            let mut w = loaded_world(IVec3::splat(-1), IVec3::splat(1));
            w.apply_edit(1, EditShape::Sphere { center: IVec3::new(2, 3, -1), radius: 9.5 }, 3);
            w.apply_edit(2, EditShape::Sphere { center: IVec3::new(9, 3, 4), radius: 6.0 }, 7);
            w
        };
        let (mut a, mut b) = (make(), make());
        let mut rng = crate::rng::Rng::new(7);
        let mut one = || std::array::from_fn(|_| rng.next_u64() & rng.next_u64());
        let bricks = [IVec3::ZERO, IVec3::new(-1, 0, 0), IVec3::new(3, 3, 3), IVec3::new(0, -1, -4), IVec3::new(900, 0, 0), IVec3::ZERO];
        let patches: Vec<Patch> = bricks.into_iter().zip([5, AIR, 5, 7, 5, AIR]).map(|(brick, material)| Patch { brick, cells: one(), material }).collect();
        for p in &patches {
            let runs: Vec<_> = (0..512)
                .filter(|i| p.cells[i / 64] >> (i % 64) & 1 != 0)
                .map(|i| i as i32)
                .map(|i| (p.brick * BRICK + IVec3::new(i % 8, i / 8 % 8, i / 64), 1, p.material))
                .collect();
            let (x, y) = (a.write_patches(vec![*p]), b.write_runs(&runs));
            assert_eq!((x.revision, x.cells_changed, x.bricks, x.chunks), (y.revision, y.cells_changed, y.bricks, y.chunks));
        }
        assert_eq!(a.dirty_bricks, b.dirty_bricks);
        // (and the same all at once)
        let mut at_once = make();
        at_once.write_patches(patches.clone());
        assert_eq!(at_once.dirty_bricks, b.dirty_bricks);
        for c in a.chunk_coords() {
            let bricks = |w: &World| w.chunk(c).unwrap().bricks().cloned().collect::<Vec<_>>();
            assert!(bricks(&a) == bricks(&b) && bricks(&at_once) == bricks(&b), "chunk {c}");
        }
        // (and worked out ahead, also where somebody wrote in between,
        // whether that is counted as a revision or not)
        let mut ahead = make();
        let prepared = ahead.snapshot().prepare_patches(patches.clone(), Told::Solid);
        ahead.apply_patches(prepared);
        assert_eq!((&ahead.dirty_bricks, ahead.revision), (&at_once.dirty_bricks, at_once.revision));
        let (mut late, mut twice) = (make(), make());
        let prepared = late.snapshot().prepare_patches(patches.clone(), Told::Solid);
        for w in [&mut late, &mut twice] {
            w.fill_box(IVec3::new(1, 2, 3), IVec3::new(6, 5, 7), 9);
        }
        late.apply_patches(prepared);
        twice.write_patches(patches);
        for c in a.chunk_coords() {
            let same = |a: &World, b: &World| a.chunk(c).unwrap().bricks().eq(b.chunk(c).unwrap().bricks());
            assert!(same(&ahead, &at_once) && same(&late, &twice), "chunk {c}");
        }
        // (and those of one material as a record that can be taken back)
        let (mut by_brick, mut by_run) = (make(), make());
        let mut once = bricks[..5].to_vec();
        once.sort_unstable_by_key(|b| (b.z, b.y, b.x));
        let patches: Vec<Patch> = once.into_iter().map(|brick| Patch { brick, cells: one(), material: 5 }).collect();
        let cells = patches.iter().flat_map(|p| (0..512).filter(|i| p.cells[i / 64] >> (i % 64) & 1 != 0).map(|i| (p.brick, i as i32)));
        let mut cells: Vec<(IVec3, MaterialId)> = cells.map(|(b, i)| (b * BRICK + IVec3::new(i % 8, i / 8 % 8, i / 64), 5)).collect();
        cells.sort_unstable_by_key(|(c, _)| (c.z, c.y, c.x));
        let (x, y) = (by_brick.write_bricks(patches), by_run.write_cells(&cells));
        assert_eq!((x.revision, x.cells_changed, &x.bricks, &x.chunks), (y.revision, y.cells_changed, &y.bricks, &y.chunks));
        assert!(x.cells().eq(y.cells()), "another record of the same");
        let sorted = |mut swaps: Vec<Swap>| {
            swaps.sort_unstable_by_key(|s| (s.brick.to_array(), s.old, s.new));
            swaps
        };
        assert_eq!(sorted(x.swaps.as_ref().unwrap().to_vec()), sorted(Swap::of_runs(&y.runs)));
        assert_eq!(by_brick.content_hash(), by_run.content_hash());
    }

    /// One brush across two chunks revises both exactly once.
    #[test]
    fn boundary_edit_revises_both_chunks_once() {
        let mut w = loaded_world(IVec3::new(-1, 0, 0), IVec3::new(0, 0, 0));
        let (st, cs) = w.apply_edit(7, EditShape::Sphere { center: IVec3::new(0, 10, 10), radius: 3.0 }, 2);
        assert_eq!(st, EditStatus::Accepted);
        assert_eq!(cs.chunks, vec![IVec3::new(-1, 0, 0), IVec3::new(0, 0, 0)]);
        assert_eq!(w.chunk(IVec3::new(-1, 0, 0)).unwrap().revision, cs.revision);
        assert_eq!(w.chunk(IVec3::new(0, 0, 0)).unwrap().revision, cs.revision);
        assert_eq!(cs.revision, 1);
    }

    /// Duplicate op id must not change the world.
    #[test]
    fn duplicate_op_is_ignored() {
        let mut w = loaded_world(IVec3::ZERO, IVec3::ZERO);
        let (s1, _) = w.apply_edit(42, EditShape::Cell(IVec3::new(1, 1, 1)), 4);
        let rev = w.revision;
        let (s2, _) = w.apply_edit(42, EditShape::Cell(IVec3::new(2, 2, 2)), 4);
        assert_eq!(s1, EditStatus::Accepted);
        assert_eq!(s2, EditStatus::Duplicate);
        assert_eq!(w.revision, rev);
        assert_eq!(w.material(IVec3::new(2, 2, 2)), AIR);
    }

    #[test]
    fn unloaded_edit_rejected_atomically() {
        let mut w = loaded_world(IVec3::ZERO, IVec3::ZERO);
        let (st, _) = w.apply_edit(1, EditShape::Sphere { center: IVec3::new(0, 5, 5), radius: 2.0 }, 1);
        assert_eq!(st, EditStatus::RejectedUnloaded);
        assert_eq!(w.material(IVec3::new(1, 5, 5)), AIR);
        assert_eq!(w.get(IVec3::new(-1, 5, 5)), Voxel::Unloaded);
    }

    /// Water does not stop a ray in any form of a brick, standing or falling.
    #[test]
    fn water_is_not_solid_however_a_brick_is_stored() {
        for water in WATERS {
            assert_eq!(Brick::Uniform(water).solid_bits(), [0; 8]);
            let mut b = Brick::Empty;
            b.set(3, water);
            b.set(70, 1);
            for _ in 0..2 {
                assert_eq!(b.solid_bits(), [0, 1 << 6, 0, 0, 0, 0, 0, 0], "{water} in {b:?}");
                b.compact();
            }
            let mut w = loaded_world(IVec3::ZERO, IVec3::ZERO);
            w.write_cells(&[(IVec3::ONE, water), (IVec3::ONE * 2, 1)]);
            assert!(!w.is_solid(IVec3::ONE) && w.is_solid(IVec3::ONE * 2));
        }
    }

    /// Brush at the shared corner of 8 chunks matches a dense reference.
    #[test]
    fn eight_chunk_corner_brush() {
        let mut w = loaded_world(IVec3::splat(-1), IVec3::splat(0));
        let shape = EditShape::Sphere { center: IVec3::ZERO, radius: 4.5 };
        let (_, cs) = w.apply_edit(1, shape, 5);
        assert_eq!(cs.chunks.len(), 8);
        let expected: std::collections::HashSet<IVec3> = shape.cells().into_iter().collect();
        for z in -8..8 {
            for y in -8..8 {
                for x in -8..8 {
                    let p = IVec3::new(x, y, z);
                    assert_eq!(w.is_solid(p), expected.contains(&p));
                }
            }
        }
    }

    #[test]
    fn a_point_in_water_knows_how_deep_it_is() {
        let mut w = loaded_world(IVec3::splat(-1), IVec3::splat(1));
        w.fill_box(IVec3::new(-9, -30, -9), IVec3::new(9, 5, 9), crate::material::ids::WATER);
        assert_eq!(w.water_over(Vec3::new(-8.5, -29.75, 3.0)), 34.75);
        assert_eq!(w.water_over(Vec3::new(0.0, 4.75, 0.0)), 0.25);
        assert_eq!((w.water_over(Vec3::new(0.0, 5.0, 0.0)), w.water_over(Vec3::new(9.5, 0.0, 0.0))), (0.0, 0.0));
    }

    /// A land made column by column is what its cells written one by one are.
    #[test]
    fn a_land_made_by_columns_is_the_same_land() {
        use crate::material::ids::{GRASS, STONE};
        let chunks = IVec3::new(3, 2, 2);
        let n = chunks * CHUNK;
        let height = |x: i32, z: i32| 20 + (x * 7 + z * 3) % 23;
        let of = |x: i32, y: i32, z: i32| match height(x, z) - y {
            ..=0 => AIR,
            1..=3 => GRASS,
            _ => STONE,
        };
        let made = World::of_columns(
            chunks,
            |x, z| (0..BRICK * BRICK).map(|i| height(x * BRICK + i % BRICK, z * BRICK + i / BRICK)).min().unwrap(),
            |&low, b| {
                if (b.y + 1) * BRICK <= low - 3 {
                    return Brick::Uniform(STONE);
                }
                let mut brick = Brick::Empty;
                for i in 0..BRICK.pow(3) {
                    let p = b * BRICK + IVec3::new(i % BRICK, i / BRICK % BRICK, i / (BRICK * BRICK));
                    brick.set(i as usize, of(p.x, p.y, p.z));
                }
                brick
            },
        );
        let mut by_hand = World::with_chunks(chunks);
        for z in 0..n.z {
            for y in 0..n.y {
                for x in 0..n.x {
                    by_hand.set_raw(IVec3::new(x, y, z), of(x, y, z));
                }
            }
        }
        by_hand.compact_all();
        for c in (0..chunks.element_product()).map(|i| IVec3::new(i % chunks.x, i / chunks.x % chunks.y, i / (chunks.x * chunks.y))) {
            let (a, b) = (made.chunk(c).unwrap(), by_hand.chunk(c).unwrap());
            assert!((0..BRICKS_PER_CHUNK).all(|slot| a.brick(slot) == b.brick(slot)), "chunk {c}");
            assert_eq!(a.stored(), b.stored(), "chunk {c}");
        }
    }

    #[test]
    fn build_a_world_by_hand() {
        let mut w = World::with_chunks(IVec3::new(2, 1, 2));
        assert_eq!(w.chunk_coords().count(), 4);
        w.fill_box(IVec3::ZERO, IVec3::new(64, 4, 64), 3);
        w.fill_box(IVec3::new(10, 4, 10), IVec3::new(12, 40, 12), 1);
        w.compact_all();
        assert_eq!(w.material(IVec3::new(63, 3, 63)), 3);
        assert_eq!(w.material(IVec3::new(63, 4, 63)), AIR);
        assert_eq!(w.material(IVec3::new(11, 39, 11)), 1);
        assert_eq!(w.material_counts()[&1], 2 * 36 * 2);
    }
}
