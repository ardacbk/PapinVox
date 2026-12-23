//! Sparse, editable voxel world.
//!
//! Layout: chunk = 32³ cells, brick = 8³ cells, 4³ = 64 bricks per chunk.
//! Empty and single-material bricks are stored as tags; mixed bricks use a
//! dense `u16` array. Air is material 0; an absent chunk is *unloaded*,
//! which is a distinct state from air.

use crate::material::WATERS;
use crate::packed::{Packed, PackedBrick};
use glam::IVec3;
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
            *self = match PackedBrick::pack(d) {
                Packed::Empty => Brick::Empty,
                Packed::Uniform(m) => Brick::Uniform(m),
                Packed::Mixed(p) => Brick::Packed(p),
            };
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
            Brick::Mixed(d) => crate::field::hew::bits_of(d, &|m| m != AIR && test(m)),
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

    /// A solid chunk stored as one fill brick.
    pub(crate) fn uniform(material: MaterialId) -> Self {
        Self { fill: Brick::Uniform(material), ..Default::default() }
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
    /// Neighbouring chunks whose shared face was touched.
    pub boundary_neighbors: Vec<IVec3>,
    /// The changed cells, as runs along +x with one old and one new value
    /// each, in the order they were written (see [`ChangeSet::cells`]). A
    /// brush row over empty or uniform bricks is one run, so a dig of a
    /// million cells is a few thousand records.
    pub runs: Vec<CellRun>,
}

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
        self.runs.iter().flat_map(|r| r.cells().map(move |p| (p, r.old, r.new)))
    }

    /// Record `len` changed cells from `start` (joined to the last run when
    /// they continue it with the same values).
    pub fn push_run(&mut self, start: IVec3, len: u32, old: MaterialId, new: MaterialId) {
        if let Some(r) = self.runs.last_mut() {
            if r.old == old && r.new == new && r.end() == start {
                r.len += len;
                return;
            }
        }
        self.runs.push(CellRun { start, len, old, new });
    }
}

/// The record's lists from what a write touched (no revision yet).
fn seal_record(cs: &mut ChangeSet, track: WriteTrack) {
    if cs.runs.is_empty() {
        return;
    }
    let neighbors = track.neighbors();
    let WriteTrack { mut bricks, mut chunks, .. } = track;
    for v in [&mut bricks, &mut chunks] {
        v.sort_unstable();
        v.dedup();
    }
    cs.cells_changed = cs.runs.iter().map(|r| r.len as usize).sum();
    cs.bricks = bricks.into_iter().map(|(x, y, z)| IVec3::new(x, y, z)).collect();
    cs.chunks = chunks.iter().map(|&(x, y, z)| IVec3::new(x, y, z)).collect();
    cs.boundary_neighbors = neighbors.into_iter().filter(|n| chunks.binary_search(n).is_err()).map(|(x, y, z)| IVec3::new(x, y, z)).collect();
}

/// The record of a write from what its segments changed, in their order
/// (sealed, no revision yet).
fn record_filled<'a>(lo: IVec3, hi: IVec3, pieces: impl IntoIterator<Item = (&'a [CellRun], &'a [(IVec3, IVec3)])>) -> ChangeSet {
    let mut cs = ChangeSet::default();
    let mut track = WriteTrack::default();
    // which bricks are listed: flags over the runs' box (a hash set
    // lookup per segment was a third of a felled tree's write)
    let mut flags = BrickFlags::new(lo, hi);
    for (runs, rows) in pieces {
        for r in runs {
            cs.push_run(r.start, r.len, r.old, r.new);
        }
        for &(a, b) in rows {
            let fl = flags.get(brick_of(a));
            let new = *fl & BrickFlags::LISTED == 0;
            *fl |= BrickFlags::LISTED;
            track.note_run_in(a, b, new);
        }
    }
    seal_record(&mut cs, track);
    cs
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

/// Patched bricks: what they are now, the cells that changed, and the runs
/// of those.
#[derive(Default)]
struct Patched {
    bricks: Vec<(IVec3, Brick, [u64; BRICK as usize])>,
    runs: Vec<CellRun>,
}

impl Patched {
    /// All `patches` of one brick of `world`.
    fn patch(&mut self, world: &World, patches: &[&Patch]) {
        let at = patches[0].brick;
        let Some(brick) = world.brick(at) else { return };
        let (mut now, mut all) = (std::borrow::Cow::Borrowed(brick), [0; BRICK as usize]);
        for p in patches {
            let there = now.bits_where(&|m| p.material == AIR || m == p.material);
            let set: [u64; BRICK as usize] = std::array::from_fn(|z| p.cells[z] & if p.material == AIR { there[z] } else { !there[z] });
            if set == [0; BRICK as usize] {
                continue;
            }
            let d = now.to_mut().cells_mut();
            for (z, mut left) in set.into_iter().enumerate() {
                all[z] |= left;
                while left != 0 {
                    let i = left.trailing_zeros();
                    // (runs stay within a row of cells)
                    let len = (left >> i).trailing_ones().min(BRICK as u32 - i % BRICK as u32);
                    left &= !((u64::MAX >> (64 - len)) << i);
                    let from = z * (BRICK * BRICK) as usize + i as usize;
                    let mut start = at * BRICK + IVec3::new(i as i32 % BRICK, i as i32 / BRICK, z as i32);
                    for run in d[from..from + len as usize].chunk_by_mut(|a, b| a == b) {
                        self.runs.push(CellRun { start, len: run.len() as u32, old: run[0], new: p.material });
                        run.fill(p.material);
                        start.x += run.len() as i32;
                    }
                }
            }
        }
        if all != [0; BRICK as usize] {
            let mut brick = now.into_owned();
            brick.compact();
            self.bricks.push((at, brick, all));
        }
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

/// What writing segments changed: the runs of cells, and the first and last
/// changed cell of each segment that changed.
#[derive(Default, Clone)]
struct Filled {
    runs: Vec<CellRun>,
    rows: Vec<(IVec3, IVec3)>,
}

/// Write segments (each inside one brick, all in chunk `ch`).
fn fill_group(ch: &mut Chunk, segs: &[(IVec3, u32, MaterialId)], out: &mut Filled) {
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
        let mut changed: Option<(i32, i32)> = None;
        ch.brick_mut(slot).fill_runs(base, n as usize, m, |k, len, old| {
            let x = p.x + k as i32;
            out.runs.push(CellRun { start: IVec3::new(x, p.y, p.z), len: len as u32, old, new: m });
            changed = Some((changed.map_or(x, |(a, _)| a), x + len as i32 - 1));
        });
        if let Some((a, b)) = changed {
            out.rows.push((IVec3::new(a, p.y, p.z), IVec3::new(b, p.y, p.z)));
        }
    }
}

/// Where a group of segments' changes are: whose `Filled`, which runs and
/// rows (none: its chunk is not loaded).
type Span = Option<(usize, std::ops::Range<usize>, std::ops::Range<usize>)>;

/// The groups' changes in their order.
fn pieces<'a>(at: &'a [Span], filled: &'a [Filled]) -> impl Iterator<Item = (&'a [CellRun], &'a [(IVec3, IVec3)])> + 'a {
    at.iter().flatten().map(move |(t, r, w)| (&filled[*t].runs[r.clone()], &filled[*t].rows[w.clone()]))
}

/// A write worked out on a snapshot, see [`World::prepare_runs`].
pub struct PreparedWrite {
    segs: Vec<(IVec3, u32, MaterialId)>,
    lo: IVec3,
    hi: IVec3,
    groups: Vec<(IVec3, std::ops::Range<usize>)>,
    /// What each thread's chunks changed.
    filled: Vec<Filled>,
    /// Where each group's changes are in `filled`.
    at: Vec<Span>,
    /// Each chunk written: the one the snapshot held and its written copy.
    chunks: Vec<(IVec3, std::sync::Arc<Chunk>, std::sync::Arc<Chunk>)>,
    record: ChangeSet,
}

/// Bricks, chunks and neighbour chunks a write touched: appended with a
/// last-value check, sorted and deduplicated at the end (the same order a
/// BTreeSet gives, at a fraction of the cost).
#[derive(Default)]
struct WriteTrack {
    bricks: Vec<(i32, i32, i32)>,
    chunks: Vec<(i32, i32, i32)>,
    /// Faces (bit per side: -x, +x, -y, +y, -z, +z) of written chunks that
    /// changed cells touch, with the last chunk's entry cached: rows cross
    /// the same chunk faces again and again.
    faces: crate::fasthash::FastMap<(i32, i32, i32), u8>,
    last_face: Option<((i32, i32, i32), u8)>,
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
}

impl WriteTrack {
    /// The cells `set` of brick `b`, all changed.
    fn note_cells(&mut self, b: IVec3, set: &[u64; BRICK as usize]) {
        const FIRST: u64 = 0x0101_0101_0101_0101;
        let (c, l) = split_cell(b * BRICK);
        self.bricks.push((b.x, b.y, b.z));
        let ck = (c.x, c.y, c.z);
        if self.chunks.last() != Some(&ck) {
            self.chunks.push(ck);
        }
        let any = set.iter().fold(0, |a, w| a | w);
        let ends = [(any & FIRST, any & FIRST << 7), (any & 0xFF, any >> 56), (set[0], set[BRICK as usize - 1])];
        let mut mask = 0u8;
        for (axis, (low, high)) in ends.into_iter().enumerate() {
            mask |= u8::from(l[axis] == 0 && low != 0) << (2 * axis);
            mask |= u8::from(l[axis] == CHUNK - BRICK && high != 0) << (2 * axis + 1);
        }
        self.note_faces(ck, mask);
    }

    /// Changed cells of one row inside one brick (same y and z, one chunk),
    /// from `first` to `last`; `new`: the first run in that brick.
    fn note_run_in(&mut self, first: IVec3, last: IVec3, new: bool) {
        let (c, l0) = split_cell(first);
        let lx1 = split_cell(last).1.x;
        let b = brick_of(first);
        let bk = (b.x, b.y, b.z);
        if new {
            self.bricks.push(bk);
            // a new brick may be in a new chunk; a known one is in a listed chunk
            let ck = (c.x, c.y, c.z);
            if self.chunks.last() != Some(&ck) {
                self.chunks.push(ck);
            }
        }
        let mut mask = 0u8;
        if l0.x == 0 {
            mask |= 1;
        }
        if lx1 == CHUNK - 1 {
            mask |= 2;
        }
        for axis in 1..3 {
            if l0[axis] == 0 {
                mask |= 1 << (2 * axis);
            }
            if l0[axis] == CHUNK - 1 {
                mask |= 2 << (2 * axis);
            }
        }
        self.note_faces((c.x, c.y, c.z), mask);
    }

    /// Changed cells lie on these faces of chunk `ck`.
    fn note_faces(&mut self, ck: (i32, i32, i32), mask: u8) {
        if mask == 0 {
            return;
        }
        if let Some((k, m)) = self.last_face {
            if k == ck && m & mask == mask {
                return;
            }
        }
        let e = self.faces.entry(ck).or_insert(0);
        *e |= mask;
        self.last_face = Some((ck, *e));
    }

    /// Neighbour chunks across the touched faces, sorted, without duplicates.
    fn neighbors(&self) -> Vec<(i32, i32, i32)> {
        let mut out = vec![];
        for (&(x, y, z), &m) in &self.faces {
            for bit in 0..6 {
                if m & (1 << bit) != 0 {
                    let mut n = IVec3::new(x, y, z);
                    n[bit / 2] += if bit % 2 == 0 { -1 } else { 1 };
                    out.push((n.x, n.y, n.z));
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

// Keep nearby edits in the same shard. A support worker can hold an
// immutable view while the main thread changes only a few local tables.
// Cloning the world then shares one directory instead of touching every
// chunk's reference count. The chunks in a copied shard are still shared.
const SHARDS: usize = 1024;
type Shard = crate::fasthash::FastMap<IVec3, std::sync::Arc<Chunk>>;

#[derive(Clone)]
pub(crate) struct ChunkMap(std::sync::Arc<Vec<std::sync::Arc<Shard>>>);

impl Default for ChunkMap {
    fn default() -> Self {
        // Empty shards share one allocation until their first write.
        let empty = std::sync::Arc::new(Shard::default());
        Self(std::sync::Arc::new(vec![empty; SHARDS]))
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
    #[inline]
    fn index_of(c: &IVec3) -> usize {
        let x = (c.x >> 2) as u32;
        let y = (c.y >> 2) as u32;
        let z = (c.z >> 2) as u32;
        (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ z.wrapping_mul(83_492_791)) as usize & (SHARDS - 1)
    }

    #[inline]
    fn shard(&self, c: &IVec3) -> &Shard {
        &self.0[Self::index_of(c)]
    }

    #[inline]
    fn shard_mut(&mut self, c: &IVec3) -> &mut Shard {
        let tables = std::sync::Arc::make_mut(&mut self.0);
        std::sync::Arc::make_mut(&mut tables[Self::index_of(c)])
    }

    #[inline]
    pub(crate) fn get(&self, c: &IVec3) -> Option<&Chunk> {
        self.shard(c).get(c).map(|a| &**a)
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, c: &IVec3) -> Option<&mut Chunk> {
        self.shard_mut(c).get_mut(c).map(std::sync::Arc::make_mut)
    }

    pub(crate) fn get_or_default(&mut self, c: IVec3) -> &mut Chunk {
        std::sync::Arc::make_mut(self.shard_mut(&c).entry(c).or_default())
    }

    pub(crate) fn contains_key(&self, c: &IVec3) -> bool {
        self.shard(c).contains_key(c)
    }

    pub(crate) fn len(&self) -> usize {
        self.0.iter().map(|s| s.len()).sum()
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &IVec3> {
        self.0.iter().flat_map(|s| s.keys())
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &Chunk> {
        self.0.iter().flat_map(|s| s.values()).map(|a| &**a)
    }

    fn shared_mut(&mut self) -> impl Iterator<Item = &mut Arc<Chunk>> {
        std::sync::Arc::make_mut(&mut self.0).iter_mut().filter(|s| !s.is_empty()).flat_map(|s| std::sync::Arc::make_mut(s).values_mut())
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&IVec3, &Chunk)> {
        self.0.iter().flat_map(|s| s.iter()).map(|(c, a)| (c, &**a))
    }

    /// Streaming can borrow generated terrain from the column cache until
    /// the first edit. Returning the Arc avoids a deep copy on eviction.
    pub(crate) fn insert_shared(&mut self, c: IVec3, chunk: std::sync::Arc<Chunk>) {
        self.shard_mut(&c).insert(c, chunk);
    }

    pub(crate) fn remove_shared(&mut self, c: &IVec3) -> Option<std::sync::Arc<Chunk>> {
        self.shard_mut(c).remove(c)
    }

    pub(crate) fn remove(&mut self, c: &IVec3) -> Option<Chunk> {
        self.shard_mut(c).remove(c).map(std::sync::Arc::unwrap_or_clone)
    }

    pub(crate) fn reserve(&mut self, n: usize) {
        if n >= SHARDS {
            for table in std::sync::Arc::make_mut(&mut self.0) {
                std::sync::Arc::make_mut(table).reserve(n.div_ceil(SHARDS));
            }
        }
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&IVec3, &Chunk) -> bool) {
        for table in std::sync::Arc::make_mut(&mut self.0) {
            if !table.is_empty() {
                std::sync::Arc::make_mut(table).retain(|c, a| keep(c, a));
            }
        }
    }
}

impl std::ops::Index<&IVec3> for ChunkMap {
    type Output = Chunk;
    fn index(&self, c: &IVec3) -> &Chunk {
        &self.shard(c)[c]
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
        self.chunks.shard(&c).get(&c)
    }

    pub fn chunk_coords(&self) -> impl Iterator<Item = &IVec3> {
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

    /// Make room for `n` more chunks.
    pub fn reserve_chunks(&mut self, n: usize) {
        self.chunks.reserve(n);
    }

    /// A world of these chunks, nothing dirty. Its tables are made for the
    /// count of them: grown a chunk at a time, each would leave the smaller
    /// ones it was copied from behind as holes in the heap.
    pub(crate) fn of_chunks(parts: Vec<Vec<(IVec3, Arc<Chunk>)>>) -> Self {
        let mut counts = vec![0usize; SHARDS];
        for (c, _) in parts.iter().flatten() {
            counts[ChunkMap::index_of(c)] += 1;
        }
        let mut shards: Vec<Shard> = counts.into_iter().map(|n| Shard::with_capacity_and_hasher(n, Default::default())).collect();
        for (c, ch) in parts.into_iter().flatten() {
            shards[ChunkMap::index_of(&c)].insert(c, ch);
        }
        World { chunks: ChunkMap(Arc::new(shards.into_iter().map(Arc::new).collect())), ..World::default() }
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

    pub fn drain_dirty_bricks(&mut self) -> Vec<IVec3> {
        if std::mem::take(&mut self.dirty_all) {
            self.dirty_bricks.extend(self.chunks.keys().map(|&c| (c, u64::MAX)));
        }
        let mut v = Vec::with_capacity(self.dirty_bricks.values().map(|m| m.count_ones() as usize).sum());
        for (chunk, mut mask) in self.dirty_bricks.drain() {
            while mask != 0 {
                let i = mask.trailing_zeros() as i32;
                mask &= mask - 1;
                v.push(chunk * BRICKS_PER_AXIS + IVec3::new(i % 4, (i / 4) % 4, i / 16));
            }
        }
        // Preserve the original drain order for all consumers.
        v.sort_unstable_by_key(|b| (b.x, b.y, b.z));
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
        let mut track = WriteTrack::default();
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
                        let f = flags.get(b0);
                        let new = *f & BrickFlags::LISTED == 0;
                        if new {
                            *f |= BrickFlags::LISTED;
                            if shape.covers(b0 * BRICK, (b0 + IVec3::ONE) * BRICK) {
                                *f |= BrickFlags::COVERED;
                                full.push(b0);
                            }
                        }
                        let covered = *f & BrickFlags::COVERED != 0;
                        track.note_run_in(IVec3::new(a, y, z), IVec3::new(b, y, z), new);
                        if !covered {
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
        self.finish_write(&mut cs, track);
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
        let mut filled = Filled::default();
        for (c, r) in group_segments(&segs) {
            if let Some(ch) = self.chunks.get_mut(&c) {
                fill_group(ch, &segs[r], &mut filled);
            }
        }
        let mut cs = record_filled(lo, hi, [(&filled.runs[..], &filled.rows[..])]);
        self.revise(&mut cs, true);
        cs
    }

    /// [`World::write_runs`] for cells that come by the brick, as those of
    /// the water do: each patch all set to its material, those of one brick
    /// in their order.
    pub fn write_patches(&mut self, patches: &[Patch]) -> ChangeSet {
        use rayon::prelude::*;
        let mut order: Vec<&Patch> = patches.iter().collect();
        // (the bricks of a chunk one after another)
        order.sort_by_cached_key(|p| (p.brick.div_euclid(IVec3::splat(BRICKS_PER_AXIS)).to_array(), p.brick.to_array()));
        let bricks: Vec<&[&Patch]> = order.chunk_by(|a, b| a.brick == b.brick).collect();
        let done: Vec<Patched> = bricks
            .par_chunks(64)
            .map(|some| {
                let mut out = Patched::default();
                some.iter().for_each(|patches| out.patch(self, patches));
                out
            })
            .collect();
        let mut cs = ChangeSet::default();
        let mut track = WriteTrack::default();
        for part in done {
            part.runs.iter().for_each(|r| cs.push_run(r.start, r.len, r.old, r.new));
            for (b, brick, set) in part.bricks {
                let (c, l) = split_cell(b * BRICK);
                self.chunks.get_mut(&c).expect("a brick that was read").put_brick(brick_slot(l), brick);
                track.note_cells(b, &set);
            }
        }
        seal_record(&mut cs, track);
        self.revise(&mut cs, false);
        cs
    }

    /// The work of [`World::write_runs`] done ahead on a snapshot of this
    /// world (on another thread): the written copies of the chunks.
    /// [`World::apply_prepared`] then puts them in where the chunk is still
    /// the one the snapshot held and writes the others as usual: the same
    /// world and the same record as `write_runs` at that moment.
    pub fn prepare_runs(&self, runs: &[(IVec3, u32, MaterialId)]) -> PreparedWrite {
        let (segs, lo, hi) = split_segments(runs);
        let groups = group_segments(&segs);
        // the chunks split among a few threads (a felled tree writes
        // hundreds), each chunk all on one
        let n = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 4) as i32;
        let part = |c: IVec3| (c.x.wrapping_mul(73_856_093) ^ c.y.wrapping_mul(19_349_663) ^ c.z.wrapping_mul(83_492_791)).rem_euclid(n);
        type Share = (Vec<(usize, std::ops::Range<usize>, std::ops::Range<usize>)>, Filled, Vec<(IVec3, std::sync::Arc<Chunk>, std::sync::Arc<Chunk>)>);
        let shares: Vec<Share> = std::thread::scope(|scope| {
            let work = |k: i32| {
                let mut copies: crate::fasthash::FastMap<IVec3, (std::sync::Arc<Chunk>, Chunk)> = Default::default();
                let (mut spans, mut f) = (vec![], Filled::default());
                for (g, (c, r)) in groups.iter().enumerate() {
                    if part(*c) != k {
                        continue;
                    }
                    let Some(base) = self.chunks.shard(c).get(c) else { continue };
                    let (r0, w0) = (f.runs.len(), f.rows.len());
                    let (_, copy) = copies.entry(*c).or_insert_with(|| (base.clone(), (**base).clone()));
                    fill_group(copy, &segs[r.clone()], &mut f);
                    spans.push((g, r0..f.runs.len(), w0..f.rows.len()));
                }
                // compacted here (on the main thread, compacting a stored
                // brick again finds nothing to do)
                let chunks = copies
                    .into_iter()
                    .map(|(c, (base, mut copy))| {
                        for slot in 0..BRICKS_PER_CHUNK {
                            copy.compact_slot(slot);
                        }
                        (c, base, std::sync::Arc::new(copy))
                    })
                    .collect();
                (spans, f, chunks)
            };
            let others: Vec<_> = (1..n).map(|k| scope.spawn(move || work(k))).collect();
            let mut out = vec![work(0)];
            out.extend(others.into_iter().map(|h| h.join().expect("preparing a write")));
            out
        });
        // the shares put back in the groups' order
        let mut at = vec![None; groups.len()];
        for (t, (spans, _, _)) in shares.iter().enumerate() {
            for (g, r, w) in spans {
                at[*g] = Some((t, r.clone(), w.clone()));
            }
        }
        let mut filled = Vec::with_capacity(shares.len());
        let mut chunks = vec![];
        for (_, f, c) in shares {
            filled.push(f);
            chunks.extend(c);
        }
        chunks.sort_unstable_by_key(|c| (c.0.x, c.0.y, c.0.z));
        // the record as it will be if no chunk changed in between
        let record = record_filled(lo, hi, pieces(&at, &filled));
        PreparedWrite { segs, lo, hi, groups, filled, at, chunks, record }
    }

    /// Write what [`World::prepare_runs`] worked out (see there).
    pub fn apply_prepared(&mut self, p: PreparedWrite) -> ChangeSet {
        let mut stale: crate::fasthash::FastSet<IVec3> = Default::default();
        let mut old = Vec::with_capacity(p.chunks.len());
        for (c, base, copy) in p.chunks {
            match self.chunks.shard_mut(&c).get_mut(&c) {
                Some(now) if std::sync::Arc::ptr_eq(now, &base) => old.push(std::mem::replace(now, copy)),
                _ => {
                    stale.insert(c);
                }
            }
        }
        // the chunks replaced (and the plan's hold on them) are freed on
        // another thread: a felled tree's are thousands of bricks
        if stale.is_empty() {
            if old.len() > 16 {
                std::thread::spawn(move || drop((old, p.filled, p.segs, p.at, p.groups)));
            }
            // nothing changed in between: the record worked out ahead holds
            let mut cs = p.record;
            self.revise(&mut cs, false);
            return cs;
        }
        if old.len() > 16 {
            std::thread::spawn(move || drop(old));
        }
        // the plan's groups where their chunk is as it was, the others
        // written now
        let (mut fresh, mut at) = (Filled::default(), p.at);
        let now = p.filled.len();
        for ((c, r), a) in p.groups.iter().zip(&mut at) {
            if stale.contains(c) {
                let (r0, w0) = (fresh.runs.len(), fresh.rows.len());
                if let Some(ch) = self.chunks.get_mut(c) {
                    fill_group(ch, &p.segs[r.clone()], &mut fresh);
                }
                *a = Some((now, r0..fresh.runs.len(), w0..fresh.rows.len()));
            }
        }
        let mut filled = p.filled;
        filled.push(fresh);
        let mut cs = record_filled(p.lo, p.hi, pieces(&at, &filled));
        self.revise(&mut cs, true);
        cs
    }

    /// One revision for the changed cells: revise the chunks, compact and
    /// mark the bricks, fill in the record.
    fn finish_write(&mut self, cs: &mut ChangeSet, track: WriteTrack) {
        seal_record(cs, track);
        self.revise(cs, true);
    }

    /// The revision for a sealed record: revise its chunks, mark its bricks
    /// (compacted first unless they are).
    fn revise(&mut self, cs: &mut ChangeSet, compact: bool) {
        if cs.runs.is_empty() {
            cs.revision = self.revision;
            return;
        }
        self.revision += 1;
        cs.revision = self.revision;
        for &c in &cs.chunks {
            self.chunks.get_mut(&c).unwrap().revision = self.revision;
        }
        // (the bricks of a chunk mostly follow one another: one lookup for them)
        let chunk_of = |b: IVec3| b.div_euclid(IVec3::splat(4));
        for bricks in cs.bricks.chunk_by(|a, b| chunk_of(*a) == chunk_of(*b)) {
            let c = chunk_of(bricks[0]);
            let slots = bricks.iter().map(|b| b.rem_euclid(IVec3::splat(4))).map(|l| (l.x + l.y * 4 + l.z * 16) as usize);
            if compact {
                if let Some(ch) = self.chunks.get_mut(&c) {
                    slots.clone().for_each(|slot| ch.compact_slot(slot));
                }
            }
            *self.dirty_bricks.entry(c).or_default() |= slots.fold(0, |all, slot| all | 1u64 << slot);
        }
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
        let threads = std::thread::available_parallelism().map_or(1, usize::from).clamp(1, chunks.len().max(1));
        let part = chunks.len().div_ceil(threads).max(1);
        let parts: Vec<WorldStats> = std::thread::scope(|sc| {
            let handles: Vec<_> = chunks.chunks(part).map(|list| sc.spawn(move || Self::stats_of(list, distinct))).collect();
            handles.into_iter().map(|h| h.join().expect("stats thread")).collect()
        });
        let mut s = WorldStats { chunks: self.chunks.len(), ..Default::default() };
        for p in parts {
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
        let mut keys: Vec<IVec3> = self.chunks.keys().copied().collect();
        keys.sort_by_key(|c| (c.x, c.y, c.z));
        let chunks = crate::gen::par_map(&keys, |c| {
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn snapshots_share_untouched_tables_and_isolate_writes() {
        use std::sync::Arc;
        let mut w = World::new();
        let a = IVec3::new(-1, 2, 3);
        let b = a - IVec3::X;
        let c = a + IVec3::X * 8;
        for key in [a, b, c] {
            w.ensure_chunk(key);
        }
        let old = w.snapshot();
        assert!(Arc::ptr_eq(&w.chunks.0, &old.chunks.0));
        w.set_raw(a * CHUNK, 1);
        assert_eq!(old.material(a * CHUNK), AIR);
        assert_eq!(w.material(a * CHUNK), 1);
        assert!(Arc::ptr_eq(&old.chunks.shard(&b)[&b], &w.chunks.shard(&b)[&b]));
        let i = ChunkMap::index_of(&c);
        assert!(Arc::ptr_eq(&old.chunks.0[i], &w.chunks.0[i]));
        w.chunks.remove(&b);
        assert!(old.chunks.contains_key(&b));
        assert!(!w.chunks.contains_key(&b));
        w.chunks.retain(|p, _| *p == a);
        assert_eq!(w.chunks.len(), 1);
        assert_eq!(old.chunks.len(), 3);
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
            assert_eq!((&ca.bricks, &ca.chunks, &ca.boundary_neighbors), (&cb.bricks, &cb.chunks, &cb.boundary_neighbors), "shape {k}");
            assert_eq!(a.content_hash(), b.content_hash(), "shape {k}");
            for c in a.chunk_coords().copied().collect::<Vec<_>>() {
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
        let mut faces = vec![];
        for &(p, _, _) in &want {
            let (c, l) = split_cell(p);
            for axis in 0..3 {
                for (edge, d) in [(0, -1), (CHUNK - 1, 1)] {
                    if l[axis] == edge {
                        let mut n = c;
                        n[axis] += d;
                        faces.push(key(n));
                    }
                }
            }
        }
        faces.sort_unstable();
        faces.dedup();
        faces.retain(|f| chunks.binary_search(f).is_err());
        let as_vec = |v: Vec<(i32, i32, i32)>| v.into_iter().map(|(x, y, z)| IVec3::new(x, y, z)).collect::<Vec<_>>();
        assert_eq!(cs.bricks, as_vec(bricks));
        assert_eq!(cs.chunks, as_vec(chunks));
        assert_eq!(cs.boundary_neighbors, as_vec(faces));
        for c in w.chunk_coords().copied().collect::<Vec<_>>() {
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
            let (x, y) = (a.write_patches(&[*p]), b.write_runs(&runs));
            assert_eq!(x.runs, y.runs);
            assert_eq!(
                (x.revision, x.cells_changed, x.bricks, x.chunks, x.boundary_neighbors),
                (y.revision, y.cells_changed, y.bricks, y.chunks, y.boundary_neighbors)
            );
        }
        assert_eq!(a.dirty_bricks, b.dirty_bricks);
        for c in a.chunk_coords() {
            assert!(a.chunk(*c).unwrap().bricks().eq(b.chunk(*c).unwrap().bricks()), "chunk {c}");
        }
    }

    /// A write worked out on a snapshot and put in later gives the world
    /// and the record `write_runs` gives, also where a chunk changed in
    /// between (written as usual) and where a chunk is written twice.
    #[test]
    fn prepared_write_matches_write_runs() {
        use crate::material::ids::{LOG, STONE};
        let mut base = loaded_world(IVec3::new(-2, 0, -2), IVec3::new(1, 1, 1));
        base.fill_box(IVec3::new(-40, 0, -40), IVec3::new(40, 30, 40), STONE);
        base.compact_all();
        let mut runs = vec![];
        for z in -30..30 {
            for y in 2..25 {
                runs.push((IVec3::new(-35 + (z & 3), y, z), 60 + (y % 7) as u32, AIR));
            }
        }
        // back into the first chunk after others: a chunk in two groups
        runs.push((IVec3::new(-35, 1, -30), 3, LOG));
        let mut a = base.snapshot();
        let mut b = base.snapshot();
        let ab = a.write_cells(&[(IVec3::new(10, 20, 10), LOG)]);
        let bb = b.write_cells(&[(IVec3::new(10, 20, 10), LOG)]);
        assert_eq!(ab.runs, bb.runs);
        let plan = b.snapshot().prepare_runs(&runs);
        // b changes a chunk the plan read after it was made
        let other = (IVec3::new(5, 3, 5), LOG);
        a.write_cells(&[other]);
        b.write_cells(&[other]);
        let ca = a.write_runs(&runs);
        let cb = b.apply_prepared(plan);
        assert_eq!(ca.runs, cb.runs);
        assert_eq!((ca.bricks, ca.chunks, ca.boundary_neighbors, ca.revision), (cb.bricks, cb.chunks, cb.boundary_neighbors, cb.revision));
        assert_eq!(a.content_hash(), b.content_hash());
        assert_eq!(a.stats().chunks, b.stats().chunks);
        // and with nothing changed in between (the record made ahead)
        let back: Vec<_> = runs.iter().map(|&(p, n, _)| (p, n, STONE)).collect();
        let plan = b.snapshot().prepare_runs(&back);
        let ca = a.write_runs(&back);
        let cb = b.apply_prepared(plan);
        assert_eq!(ca.runs, cb.runs);
        assert_eq!(
            (ca.bricks, ca.chunks, ca.boundary_neighbors, ca.revision, ca.cells_changed),
            (cb.bricks, cb.chunks, cb.boundary_neighbors, cb.revision, cb.cells_changed)
        );
        assert_eq!(a.content_hash(), b.content_hash());
        assert_eq!(a.drain_dirty_bricks(), b.drain_dirty_bricks());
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
