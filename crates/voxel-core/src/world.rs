//! P02 — Sparse, editable voxel world.
//!
//! Layout: chunk = 32³ cells, brick = 8³ cells, 4³ = 64 bricks per chunk.
//! Empty and single-material bricks are stored as tags; mixed bricks use a
//! dense `u16` array. Air is material 0; an absent chunk is *unloaded*,
//! which is a distinct state from air.

use crate::packed::{Packed, PackedBrick};
use glam::IVec3;
use std::collections::{BTreeSet, HashMap};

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
fn brick_slot(local_cell: IVec3) -> usize {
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
        if self.mask & (1 << slot) == 0 {
            return;
        }
        let k = self.rank(slot);
        self.list[k].compact();
        if self.list[k] == self.fill {
            self.list.remove(k);
            self.mask &= !(1 << slot);
        }
    }

    /// Compact every brick and re-pick the fill brick (the most common empty
    /// or uniform brick), storing only the others.
    pub fn compact(&mut self) {
        let mut all: Vec<Brick> = self.bricks().cloned().collect();
        for b in all.iter_mut() {
            b.compact();
        }
        let mut best = (0usize, Brick::Empty);
        for b in all.iter().filter(|b| matches!(b, Brick::Empty | Brick::Uniform(_))) {
            let n = all.iter().filter(|o| *o == b).count();
            if n > best.0 {
                best = (n, b.clone());
            }
            if n > BRICKS_PER_CHUNK / 2 {
                break;
            }
        }
        self.fill = best.1;
        self.mask = 0;
        self.list.clear();
        for (i, b) in all.into_iter().enumerate() {
            if b != self.fill {
                self.mask |= 1 << i;
                self.list.push(b);
            }
        }
        self.list.shrink_to_fit();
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
        match *self {
            EditShape::Cell(p) => vec![p],
            EditShape::Sphere { center, radius } => {
                let r = radius.ceil() as i32;
                let r2 = radius * radius;
                let mut v = Vec::new();
                for z in -r..=r {
                    for y in -r..=r {
                        for x in -r..=r {
                            let d2 = (x * x + y * y + z * z) as f32;
                            if d2 <= r2 {
                                v.push(center + IVec3::new(x, y, z));
                            }
                        }
                    }
                }
                v
            }
            EditShape::Box { min, max } => {
                let mut v = Vec::new();
                for z in min.z..max.z {
                    for y in min.y..max.y {
                        for x in min.x..max.x {
                            v.push(IVec3::new(x, y, z));
                        }
                    }
                }
                v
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
    /// (cell, old, new) for undo / mass accounting.
    pub cells: Vec<(IVec3, MaterialId, MaterialId)>,
}

#[derive(Default)]
pub struct World {
    pub(crate) chunks: crate::fasthash::FastMap<IVec3, Chunk>,
    pub revision: u64,
    pub(crate) applied_ops: std::collections::HashSet<u64>,
    /// Bricks changed since last drain (for GPU upload).
    dirty_bricks: BTreeSet<(i32, i32, i32)>,
    /// Every brick is dirty (fresh world / load); avoids a set of millions of entries.
    dirty_all: bool,
}

impl World {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ensure_chunk(&mut self, c: IVec3) -> &mut Chunk {
        self.chunks.entry(c).or_default()
    }

    pub fn chunk(&self, c: IVec3) -> Option<&Chunk> {
        self.chunks.get(&c)
    }

    pub fn chunk_coords(&self) -> impl Iterator<Item = &IVec3> {
        self.chunks.keys()
    }

    pub fn unload_chunk(&mut self, c: IVec3) -> Option<Chunk> {
        self.chunks.remove(&c)
    }

    pub fn insert_chunk(&mut self, c: IVec3, chunk: Chunk) {
        self.chunks.insert(c, chunk);
        if self.dirty_all {
            return;
        }
        for i in 0..BRICKS_PER_CHUNK as i32 {
            let b = IVec3::new(i % 4, (i / 4) % 4, i / 16);
            let g = c * BRICKS_PER_AXIS + b;
            self.dirty_bricks.insert((g.x, g.y, g.z));
        }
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

    /// Material at a cell; unloaded reads as air.
    #[inline]
    pub fn material(&self, p: IVec3) -> MaterialId {
        let (c, l) = split_cell(p);
        self.chunks.get(&c).map_or(AIR, |ch| ch.get(l))
    }

    #[inline]
    pub fn is_solid(&self, p: IVec3) -> bool {
        self.material(p) != AIR
    }

    /// Brick at a global brick coordinate (None when the chunk is unloaded).
    pub fn brick(&self, b: IVec3) -> Option<&Brick> {
        let c = IVec3::new(b.x.div_euclid(4), b.y.div_euclid(4), b.z.div_euclid(4));
        let l = IVec3::new(b.x.rem_euclid(4), b.y.rem_euclid(4), b.z.rem_euclid(4));
        self.chunks.get(&c).map(|ch| ch.brick((l.x + l.y * 4 + l.z * 16) as usize))
    }

    /// Generator-side write: no revision, creates the chunk if needed.
    pub fn set_raw(&mut self, p: IVec3, m: MaterialId) -> MaterialId {
        let (c, l) = split_cell(p);
        self.ensure_chunk(c).set(l, m)
    }

    pub fn compact_all(&mut self) {
        for ch in self.chunks.values_mut() {
            ch.compact();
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
            for &c in self.chunks.keys() {
                for i in 0..BRICKS_PER_CHUNK as i32 {
                    let g = c * BRICKS_PER_AXIS + IVec3::new(i % 4, (i / 4) % 4, i / 16);
                    self.dirty_bricks.insert((g.x, g.y, g.z));
                }
            }
        }
        let v = self.dirty_bricks.iter().map(|&(x, y, z)| IVec3::new(x, y, z)).collect();
        self.dirty_bricks.clear();
        v
    }

    /// Apply an edit as one transaction. Each touched chunk is revised once.
    pub fn apply_edit(&mut self, op_id: u64, shape: EditShape, material: MaterialId) -> (EditStatus, ChangeSet) {
        if self.applied_ops.contains(&op_id) {
            return (EditStatus::Duplicate, ChangeSet { revision: self.revision, ..Default::default() });
        }
        let cells: Vec<(IVec3, MaterialId)> = shape.cells().into_iter().map(|p| (p, material)).collect();
        // Reject atomically if any cell is in an unloaded chunk.
        let mut last = None;
        if cells.iter().any(|&(p, _)| {
            let c = split_cell(p).0;
            if last == Some(c) {
                return false;
            }
            last = Some(c);
            !self.chunks.contains_key(&c)
        }) {
            return (EditStatus::RejectedUnloaded, ChangeSet { revision: self.revision, ..Default::default() });
        }
        self.applied_ops.insert(op_id);
        (EditStatus::Accepted, self.write_cells(&cells))
    }

    /// Transactional multi-material write (cells in unloaded chunks are skipped).
    /// One revision for the whole batch; touched bricks are compacted and marked dirty.
    pub fn write_cells(&mut self, cells: &[(IVec3, MaterialId)]) -> ChangeSet {
        let mut cs = ChangeSet::default();
        // appended with a last-value check, sorted and deduplicated at the end
        // (the same order a BTreeSet gives, at a fraction of the cost)
        let mut bricks: Vec<(i32, i32, i32)> = Vec::new();
        let mut chunks: Vec<(i32, i32, i32)> = Vec::new();
        let mut neighbors: Vec<(i32, i32, i32)> = Vec::new();
        // consecutive cells in the same chunk share one table lookup
        let mut i = 0;
        while i < cells.len() {
            let c = split_cell(cells[i].0).0;
            let mut j = i + 1;
            while j < cells.len() && split_cell(cells[j].0).0 == c {
                j += 1;
            }
            let Some(ch) = self.chunks.get_mut(&c) else {
                i = j;
                continue;
            };
            for &(p, material) in &cells[i..j] {
                let l = split_cell(p).1;
                let old = ch.set(l, material);
                if old == material {
                    continue;
                }
                cs.cells.push((p, old, material));
                let b = brick_of(p);
                let bk = (b.x, b.y, b.z);
                if bricks.last() != Some(&bk) {
                    bricks.push(bk);
                }
                let ck = (c.x, c.y, c.z);
                if chunks.last() != Some(&ck) {
                    chunks.push(ck);
                }
                // A change on a chunk face invalidates the neighbour's derived data too.
                for axis in 0..3 {
                    if l[axis] == 0 {
                        let mut n = c;
                        n[axis] -= 1;
                        neighbors.push((n.x, n.y, n.z));
                    }
                    if l[axis] == CHUNK - 1 {
                        let mut n = c;
                        n[axis] += 1;
                        neighbors.push((n.x, n.y, n.z));
                    }
                }
            }
            i = j;
        }
        if cs.cells.is_empty() {
            cs.revision = self.revision;
            return cs;
        }
        for v in [&mut bricks, &mut chunks, &mut neighbors] {
            v.sort_unstable();
            v.dedup();
        }
        self.revision += 1;
        cs.revision = self.revision;
        for &(x, y, z) in &chunks {
            let ch = self.chunks.get_mut(&IVec3::new(x, y, z)).unwrap();
            ch.revision = self.revision;
        }
        for &(x, y, z) in &bricks {
            let b = IVec3::new(x, y, z);
            let c = IVec3::new(b.x.div_euclid(4), b.y.div_euclid(4), b.z.div_euclid(4));
            let l = IVec3::new(b.x.rem_euclid(4), b.y.rem_euclid(4), b.z.rem_euclid(4));
            if let Some(ch) = self.chunks.get_mut(&c) {
                ch.compact_slot((l.x + l.y * 4 + l.z * 16) as usize);
            }
            self.dirty_bricks.insert((x, y, z));
        }
        cs.cells_changed = cs.cells.len();
        cs.bricks = bricks.into_iter().map(|(x, y, z)| IVec3::new(x, y, z)).collect();
        cs.chunks = chunks.iter().map(|&(x, y, z)| IVec3::new(x, y, z)).collect();
        cs.boundary_neighbors = neighbors.into_iter().filter(|n| chunks.binary_search(n).is_err()).map(|(x, y, z)| IVec3::new(x, y, z)).collect();
        cs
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

    pub fn stats(&self) -> WorldStats {
        let mut s = WorldStats { chunks: self.chunks.len(), ..Default::default() };
        for ch in self.chunks.values() {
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
                        let mut seen: Vec<MaterialId> = Vec::new();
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

    /// Order-independent FNV-style hash of all solid cells (deterministic).
    pub fn content_hash(&self) -> u64 {
        let mut keys: Vec<&IVec3> = self.chunks.keys().collect();
        keys.sort_by_key(|c| (c.x, c.y, c.z));
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        };
        for c in keys {
            let ch = &self.chunks[c];
            mix(c.x as u64);
            mix(c.y as u64);
            mix(c.z as u64);
            for b in ch.bricks() {
                for i in 0..CELLS_PER_BRICK {
                    mix(b.get(i) as u64);
                }
            }
        }
        h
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

    /// P02-T01: addressing round trip on boundary values on every axis.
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

    /// P02-T02: 10k random add/remove commands vs dense reference grid.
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

    /// P02-T03: add then remove a single cell returns storage to baseline.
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

    /// P02-T04: one brush across two chunks revises both exactly once.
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

    /// P04-T03: duplicate op id must not change the world.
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

    /// P04-T02: brush at the shared corner of 8 chunks matches a dense reference.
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
}
