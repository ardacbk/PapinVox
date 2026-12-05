//! P03/P04 — ray traversal.
//!
//! * [`raycast_reference`]: plain single-level Amanatides–Woo DDA over cells,
//!   reading the sparse [`World`] directly. This is the independent reference.
//! * [`GpuGrid`]: the exact byte layout uploaded to the GPU (brick index +
//!   brick pool of packed u16 pairs) and [`GpuGrid::raycast`], a line-by-line
//!   CPU mirror of the WGSL two-level traversal in `voxel-render`.
//!
//! Units: 1.0 = one cell (10 cm). `t` is the distance along a normalised dir.
//! Conventions shared by both:
//! * half-open cells: cell c covers [c, c+1);
//! * exact ties between axes advance all tied axes together;
//! * the reported normal uses axis priority x > y > z among tied axes;
//! * a ray starting inside a solid cell hits it at t = 0 with normal 0.

use crate::material::blocks_ray;
use crate::packed::{Packed, PackedBrick};
use crate::world::{Brick, MaterialId, World, AIR, BRICK};
use glam::{IVec3, Vec3};
use std::collections::HashMap;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Hit {
    pub cell: IVec3,
    pub normal: IVec3,
    pub t: f32,
    pub material: MaterialId,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum RayResult {
    Hit(Hit),
    Miss,
    StepLimit,
}

impl RayResult {
    pub fn hit(&self) -> Option<Hit> {
        match self {
            RayResult::Hit(h) => Some(*h),
            _ => None,
        }
    }
}

#[inline]
fn inv_dir(d: Vec3) -> Vec3 {
    Vec3::new(
        if d.x != 0.0 { 1.0 / d.x } else { f32::INFINITY },
        if d.y != 0.0 { 1.0 / d.y } else { f32::INFINITY },
        if d.z != 0.0 { 1.0 / d.z } else { f32::INFINITY },
    )
}

/// Slab test against [lo, hi). Returns (t_enter, t_exit, entry_axis).
fn slab(o: Vec3, inv: Vec3, lo: Vec3, hi: Vec3) -> (f32, f32, i32) {
    let mut t0 = f32::NEG_INFINITY;
    let mut t1 = f32::INFINITY;
    let mut axis = -1;
    for a in 0..3 {
        if inv[a].is_infinite() {
            if o[a] < lo[a] || o[a] >= hi[a] {
                return (1.0, 0.0, -1);
            }
            continue;
        }
        let ta = (lo[a] - o[a]) * inv[a];
        let tb = (hi[a] - o[a]) * inv[a];
        let (n, f) = if ta < tb { (ta, tb) } else { (tb, ta) };
        if n > t0 {
            t0 = n;
            axis = a as i32;
        }
        t1 = t1.min(f);
    }
    (t0, t1, axis)
}

/// Next boundary distance for each axis, computed fresh from the integer cell
/// (no accumulation) so every implementation produces bit-identical values.
#[inline]
fn next_t(cell: IVec3, scale: i32, step: IVec3, o: Vec3, inv: Vec3) -> Vec3 {
    let mut r = Vec3::splat(f32::INFINITY);
    for a in 0..3 {
        if step[a] != 0 {
            let b = (cell[a] + if step[a] > 0 { 1 } else { 0 }) * scale;
            r[a] = (b as f32 - o[a]) * inv[a];
        }
    }
    r
}

/// Advance: returns (t, mask of tied axes, first axis by priority).
#[inline]
fn advance(tm: Vec3) -> (f32, IVec3, usize) {
    let m = tm.x.min(tm.y).min(tm.z);
    let mask = IVec3::new((tm.x == m) as i32, (tm.y == m) as i32, (tm.z == m) as i32);
    let first = if mask.x != 0 {
        0
    } else if mask.y != 0 {
        1
    } else {
        2
    };
    (m, mask, first)
}

/// Direction-aware cell lookup: a point exactly on a boundary belongs to the
/// cell the ray is moving *into* (consistent with the tie rule).
#[inline]
fn cell_at(p: Vec3, step: IVec3) -> IVec3 {
    let mut c = p.floor().as_ivec3();
    for a in 0..3 {
        if step[a] < 0 {
            c[a] = p[a].ceil() as i32 - 1;
        }
    }
    c
}

#[inline]
fn sign(d: Vec3) -> IVec3 {
    IVec3::new(
        if d.x > 0.0 {
            1
        } else if d.x < 0.0 {
            -1
        } else {
            0
        },
        if d.y > 0.0 {
            1
        } else if d.y < 0.0 {
            -1
        } else {
            0
        },
        if d.z > 0.0 {
            1
        } else if d.z < 0.0 {
            -1
        } else {
            0
        },
    )
}

/// Independent reference: one cell at a time, inside the box [bmin, bmax).
pub fn raycast_reference(world: &World, bmin: IVec3, bmax: IVec3, o: Vec3, d: Vec3, max_steps: u32) -> RayResult {
    let inv = inv_dir(d);
    let (t0, t1, entry_axis) = slab(o, inv, bmin.as_vec3(), bmax.as_vec3());
    let t_start = t0.max(0.0);
    if t1 < t_start {
        return RayResult::Miss;
    }
    let step = sign(d);
    let p = o + d * t_start;
    let mut cell = cell_at(p, step).clamp(bmin, bmax - IVec3::ONE);
    let mut normal = IVec3::ZERO;
    if t0 > 0.0 && entry_axis >= 0 {
        normal[entry_axis as usize] = -step[entry_axis as usize];
    }
    let mut t = t_start;
    for _ in 0..max_steps {
        let m = world.material(cell);
        if blocks_ray(m) {
            return RayResult::Hit(Hit { cell, normal, t, material: m });
        }
        let tm = next_t(cell, 1, step, o, inv);
        let (tn, mask, first) = advance(tm);
        t = tn;
        cell += step * mask;
        normal = IVec3::ZERO;
        normal[first] = -step[first];
        if cell.cmplt(bmin).any() || cell.cmpge(bmax).any() {
            return RayResult::Miss;
        }
    }
    RayResult::StepLimit
}

/// Independent reference for the renderer's water segment (P09-T03): distance
/// to the first WATER cell along the ray and to the first open non-water cell
/// after it (-1 = none), plus the opaque hit.
pub fn water_segment_reference(world: &World, bmin: IVec3, bmax: IVec3, o: Vec3, d: Vec3, max_steps: u32) -> (f32, f32, RayResult) {
    let (mut entry, mut exit) = (-1.0f32, -1.0f32);
    let inv = inv_dir(d);
    let (t0, t1, _) = slab(o, inv, bmin.as_vec3(), bmax.as_vec3());
    let mut t = t0.max(0.0);
    if t1 < t {
        return (entry, exit, RayResult::Miss);
    }
    let step = sign(d);
    let mut cell = cell_at(o + d * t, step).clamp(bmin, bmax - IVec3::ONE);
    for _ in 0..max_steps {
        let m = world.material(cell);
        if m == crate::material::ids::WATER {
            if entry < 0.0 {
                entry = t;
            }
        } else if entry >= 0.0 && exit < 0.0 && !blocks_ray(m) {
            exit = t;
        }
        if blocks_ray(m) {
            return (entry, exit, RayResult::Hit(Hit { cell, normal: IVec3::ZERO, t, material: m }));
        }
        let (tn, mask, _) = advance(next_t(cell, 1, step, o, inv));
        t = tn;
        cell += step * mask;
        if cell.cmplt(bmin).any() || cell.cmpge(bmax).any() {
            return (entry, exit, RayResult::Miss);
        }
    }
    (entry, exit, RayResult::StepLimit)
}

// ---------------------------------------------------------------------------
// GPU layout
// ---------------------------------------------------------------------------

/// Brick index entry encoding (u32):
/// * `0`                  → empty brick
/// * `UNIFORM | mat`      → whole brick is `mat`
/// * otherwise `offset+1` → packed brick record at word `offset` of the pool
///   (layout in [`crate::packed`]).
pub const UNIFORM_BIT: u32 = 0x8000_0000;

/// World-grid entry of an empty brick whose whole group of 4³ bricks (one
/// chunk-sized block of the grid, counted from the grid origin) is empty. The
/// traversal then steps over the whole group at once. Body grids never use it.
pub const EMPTY_GROUP: u32 = 0x4000_0000;

/// Bricks per side of a skip group.
pub const GROUP: i32 = 4;

#[inline]
fn is_empty_entry(e: u32) -> bool {
    e == 0 || e == EMPTY_GROUP
}

/// What must be uploaded after an update.
#[derive(Debug, Clone, Default)]
pub struct Upload {
    pub index_entries: Vec<(u32, u32)>, // (brick linear index, entry)
    pub pool_ranges: Vec<(u32, u32)>,   // (word offset, word count)
    pub pool_grew: bool,
    /// The body index region (after the world index) was rebuilt.
    pub bodies_changed: bool,
}

/// Where one body's bricks live on the GPU. Its index region starts at
/// `index_base` in the combined [world | bodies] index buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySlot {
    pub id: u64,
    pub revision: u64,
    pub index_base: u32,
    pub dims_bricks: IVec3,
}

/// (brick linear index, written pool range, pool grew)
pub type BrickWrite = (u32, Option<(u32, u32)>, bool);

pub struct GpuGrid {
    /// Brick-grid origin in global brick coordinates.
    pub origin_brick: IVec3,
    /// Grid size in bricks.
    pub dims: IVec3,
    pub index: Vec<u32>,
    /// Word heap of packed brick records.
    pub pool: Vec<u32>,
    /// brick linear index → (offset, len) of its record
    alloc: HashMap<u32, (u32, u32)>,
    /// free records by exact length (segregated free lists)
    free: HashMap<u32, Vec<u32>>,
    pub uploaded_bytes_last: usize,
    /// Body brick entries, placed after the world index on the GPU.
    pub body_index: Vec<u32>,
    pub body_slots: Vec<BodySlot>,
    body_records: Vec<(u32, u32)>,
    /// Grid size in skip groups.
    gdims: IVec3,
    /// Non-empty bricks per skip group.
    group_fill: Vec<u16>,
    /// Entries rewritten as a side effect of a group changing state.
    touched: Vec<u32>,
}

impl GpuGrid {
    pub fn new(origin_brick: IVec3, dims: IVec3) -> Self {
        let n = (dims.x * dims.y * dims.z) as usize;
        let gdims = (dims + IVec3::splat(GROUP - 1)) / GROUP;
        Self {
            origin_brick,
            dims,
            index: vec![EMPTY_GROUP; n],
            gdims,
            group_fill: vec![0; (gdims.x * gdims.y * gdims.z) as usize],
            touched: Vec::new(),
            pool: Vec::new(),
            alloc: HashMap::new(),
            free: HashMap::new(),
            uploaded_bytes_last: 0,
            body_index: vec![],
            body_slots: vec![],
            body_records: vec![],
        }
    }

    pub fn from_world(world: &World, origin_brick: IVec3, dims: IVec3) -> Self {
        let mut g = Self::new(origin_brick, dims);
        for z in 0..dims.z {
            for y in 0..dims.y {
                for x in 0..dims.x {
                    g.set_brick(world, origin_brick + IVec3::new(x, y, z));
                }
            }
        }
        g.touched.clear();
        g
    }

    pub fn size_cells(&self) -> IVec3 {
        self.dims * BRICK
    }

    #[inline]
    fn linear(&self, local_brick: IVec3) -> Option<u32> {
        if local_brick.cmplt(IVec3::ZERO).any() || local_brick.cmpge(self.dims).any() {
            return None;
        }
        Some((local_brick.x + local_brick.y * self.dims.x + local_brick.z * self.dims.x * self.dims.y) as u32)
    }

    /// Pool size in u32 words.
    pub fn pool_words(&self) -> usize {
        self.pool.len()
    }

    /// Words currently free inside the pool (fragmentation).
    pub fn free_words(&self) -> usize {
        self.free.iter().map(|(len, v)| *len as usize * v.len()).sum()
    }

    /// Store a record in the pool (exact-size free list first). Returns (offset, grew).
    fn alloc_words(&mut self, words: &[u32]) -> (u32, bool) {
        let len = words.len() as u32;
        let (off, grew) = match self.free.get_mut(&len).and_then(|v| v.pop()) {
            Some(o) => (o, false),
            None => {
                let o = self.pool.len() as u32;
                self.pool.resize(self.pool.len() + len as usize, 0);
                (o, true)
            }
        };
        self.pool[off as usize..(off + len) as usize].copy_from_slice(words);
        (off, grew)
    }

    /// Re-encode the body volumes when the set of (id, shape revision) changed.
    /// Poses are not stored here: they are uploaded every frame by the renderer.
    pub fn set_bodies(&mut self, bodies: &[crate::body::VoxelBody]) -> Option<Upload> {
        let same = self.body_slots.len() == bodies.len() && self.body_slots.iter().zip(bodies).all(|(s, b)| s.id == b.id && s.revision == b.revision);
        if same {
            return None;
        }
        for (off, len) in std::mem::take(&mut self.body_records) {
            self.free.entry(len).or_default().push(off);
        }
        self.body_index.clear();
        self.body_slots.clear();
        let mut up = Upload { bodies_changed: true, ..Default::default() };
        let base = self.index.len() as u32;
        for b in bodies {
            let db = (b.dims + IVec3::splat(BRICK - 1)) / BRICK;
            let slot = BodySlot { id: b.id, revision: b.revision, index_base: base + self.body_index.len() as u32, dims_bricks: db };
            for bz in 0..db.z {
                for by in 0..db.y {
                    for bx in 0..db.x {
                        let o = IVec3::new(bx, by, bz) * BRICK;
                        let mut d = [AIR; crate::world::CELLS_PER_BRICK];
                        for (i, v) in d.iter_mut().enumerate() {
                            let i = i as i32;
                            *v = b.get(o + IVec3::new(i % 8, (i / 8) % 8, i / 64));
                        }
                        let entry = match PackedBrick::pack(&d) {
                            Packed::Empty => 0,
                            Packed::Uniform(m) => UNIFORM_BIT | m as u32,
                            Packed::Mixed(p) => {
                                let (off, grew) = self.alloc_words(&p.words);
                                up.pool_grew |= grew;
                                up.pool_ranges.push((off, p.words.len() as u32));
                                self.body_records.push((off, p.words.len() as u32));
                                off + 1
                            }
                        };
                        self.body_index.push(entry);
                    }
                }
            }
            self.body_slots.push(slot);
        }
        self.uploaded_bytes_last = self.body_index.len() * 4 + up.pool_ranges.iter().map(|r| r.1 as usize * 4).sum::<usize>();
        Some(up)
    }

    fn release(&mut self, li: u32) {
        if let Some((off, len)) = self.alloc.remove(&li) {
            // Safe to reuse: queue writes are ordered after in-flight GPU work.
            self.free.entry(len).or_default().push(off);
        }
    }

    /// Re-encode one global brick. Returns (linear index, written range, grew).
    pub fn set_brick(&mut self, world: &World, gb: IVec3) -> Option<BrickWrite> {
        let li = self.linear(gb - self.origin_brick)?;
        let brick = world.brick(gb).cloned().unwrap_or(Brick::Empty);
        let packed = match brick {
            Brick::Mixed(d) => match PackedBrick::pack(&d) {
                Packed::Empty => Brick::Empty,
                Packed::Uniform(m) => Brick::Uniform(m),
                Packed::Mixed(p) => Brick::Packed(p),
            },
            other => other,
        };
        let mut grew = false;
        let (entry, range) = match packed {
            Brick::Empty => {
                self.release(li);
                (0, None)
            }
            Brick::Uniform(m) => {
                self.release(li);
                (UNIFORM_BIT | m as u32, None)
            }
            Brick::Packed(p) => {
                let len = p.words.len() as u32;
                let off = match self.alloc.get(&li) {
                    Some(&(o, l)) if l == len => {
                        self.pool[o as usize..(o + len) as usize].copy_from_slice(&p.words);
                        o
                    }
                    _ => {
                        self.release(li);
                        let (o, g) = self.alloc_words(&p.words);
                        grew = g;
                        self.alloc.insert(li, (o, len));
                        o
                    }
                };
                (off + 1, Some((off, len)))
            }
            Brick::Mixed(_) => unreachable!(),
        };
        let local = gb - self.origin_brick;
        let g = self.group_linear(local);
        let was = !is_empty_entry(self.index[li as usize]);
        let now = entry != 0;
        if was != now {
            if now {
                self.group_fill[g] += 1;
                if self.group_fill[g] == 1 {
                    self.fill_group(local, 0);
                }
            } else {
                self.group_fill[g] -= 1;
                if self.group_fill[g] == 0 {
                    self.fill_group(local, EMPTY_GROUP);
                }
            }
        }
        self.index[li as usize] = if entry == 0 && self.group_fill[g] == 0 { EMPTY_GROUP } else { entry };
        Some((li, range, grew))
    }

    #[inline]
    fn group_linear(&self, local: IVec3) -> usize {
        let q = local / GROUP;
        (q.x + q.y * self.gdims.x + q.z * self.gdims.x * self.gdims.y) as usize
    }

    /// Set every empty entry of the group holding `local` to `v` (0 or EMPTY_GROUP).
    fn fill_group(&mut self, local: IVec3, v: u32) {
        let lo = (local / GROUP) * GROUP;
        let hi = (lo + IVec3::splat(GROUP)).min(self.dims);
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let li = (x + y * self.dims.x + z * self.dims.x * self.dims.y) as u32;
                    if is_empty_entry(self.index[li as usize]) && self.index[li as usize] != v {
                        self.index[li as usize] = v;
                        self.touched.push(li);
                    }
                }
            }
        }
    }

    /// Number of skip groups with no bricks (for stats).
    pub fn empty_groups(&self) -> usize {
        self.group_fill.iter().filter(|&&n| n == 0).count()
    }

    /// Apply a list of changed global bricks; returns what must be uploaded.
    pub fn update(&mut self, world: &World, bricks: &[IVec3]) -> Upload {
        let mut up = Upload::default();
        let mut lis = Vec::with_capacity(bricks.len());
        for &b in bricks {
            if let Some((li, range, grew)) = self.set_brick(world, b) {
                lis.push(li);
                if let Some(r) = range {
                    up.pool_ranges.push(r);
                }
                up.pool_grew |= grew;
            }
        }
        lis.append(&mut self.touched);
        lis.sort_unstable();
        lis.dedup();
        up.index_entries = lis.into_iter().map(|li| (li, self.index[li as usize])).collect();
        self.uploaded_bytes_last = up.index_entries.len() * 4 + up.pool_ranges.iter().map(|r| r.1 as usize * 4).sum::<usize>();
        up
    }

    #[inline]
    fn cell_mat(&self, entry: u32, local: IVec3) -> MaterialId {
        if entry & UNIFORM_BIT != 0 {
            return (entry & 0xFFFF) as MaterialId;
        }
        let off = (entry - 1) as usize;
        let i = (local.x + local.y * 8 + local.z * 64) as usize;
        crate::packed::decode(&self.pool[off..], i)
    }

    /// Material at a grid-local cell (for tests).
    pub fn material_local(&self, c: IVec3) -> MaterialId {
        let b = IVec3::new(c.x.div_euclid(8), c.y.div_euclid(8), c.z.div_euclid(8));
        match self.linear(b) {
            None => AIR,
            Some(li) => {
                let e = self.index[li as usize];
                if is_empty_entry(e) {
                    AIR
                } else {
                    self.cell_mat(e, c - b * 8)
                }
            }
        }
    }

    /// CPU mirror of the WGSL two-level traversal. `o` is in global cell units.
    /// Returned cell is global.
    pub fn raycast(&self, o_global: Vec3, d: Vec3, max_steps: u32) -> RayResult {
        let shift = (self.origin_brick * BRICK).as_vec3();
        let o = o_global - shift;
        let size = self.size_cells();
        let inv = inv_dir(d);
        let (t0, t1, entry_axis) = slab(o, inv, Vec3::ZERO, size.as_vec3());
        let mut t = t0.max(0.0);
        if t1 < t {
            return RayResult::Miss;
        }
        let step = sign(d);
        let p = o + d * t;
        let mut bcell = cell_at(p / 8.0, step).clamp(IVec3::ZERO, self.dims - IVec3::ONE);
        let mut normal = IVec3::ZERO;
        if t0 > 0.0 && entry_axis >= 0 {
            normal[entry_axis as usize] = -step[entry_axis as usize];
        }
        let mut steps = 0u32;
        loop {
            let li = (bcell.x + bcell.y * self.dims.x + bcell.z * self.dims.x * self.dims.y) as usize;
            let entry = self.index[li];
            if entry == EMPTY_GROUP {
                // step over the whole empty group
                steps += 1;
                if steps > max_steps {
                    return RayResult::StepLimit;
                }
                let group = bcell.div_euclid(IVec3::splat(GROUP));
                let tm = next_t(group, GROUP * BRICK, step, o, inv);
                let (tn, mask, first) = advance(tm);
                t = tn;
                let ng = group + step * mask;
                normal = IVec3::ZERO;
                normal[first] = -step[first];
                let glo = ng * GROUP;
                bcell = cell_at((o + d * t) / 8.0, step).clamp(glo, glo + IVec3::splat(GROUP - 1));
                if bcell.cmplt(IVec3::ZERO).any() || bcell.cmpge(self.dims).any() {
                    return RayResult::Miss;
                }
                continue;
            }
            if entry != 0 {
                let p = o + d * t;
                let base = bcell * 8;
                let mut c = (cell_at(p, step) - base).clamp(IVec3::ZERO, IVec3::splat(7));
                let mut tc = t;
                let mut n = normal;
                loop {
                    steps += 1;
                    if steps > max_steps {
                        return RayResult::StepLimit;
                    }
                    let m = self.cell_mat(entry, c);
                    if blocks_ray(m) {
                        let cell = base + c + self.origin_brick * BRICK;
                        return RayResult::Hit(Hit { cell, normal: n, t: tc, material: m });
                    }
                    let tm = next_t(base + c, 1, step, o, inv);
                    let (tn, mask, first) = advance(tm);
                    tc = tn;
                    c += step * mask;
                    n = IVec3::ZERO;
                    n[first] = -step[first];
                    if c.cmplt(IVec3::ZERO).any() || c.cmpgt(IVec3::splat(7)).any() {
                        break;
                    }
                }
            }
            steps += 1;
            if steps > max_steps {
                return RayResult::StepLimit;
            }
            let tm = next_t(bcell, 8, step, o, inv);
            let (tn, mask, first) = advance(tm);
            t = tn;
            bcell += step * mask;
            normal = IVec3::ZERO;
            normal[first] = -step[first];
            if bcell.cmplt(IVec3::ZERO).any() || bcell.cmpge(self.dims).any() {
                return RayResult::Miss;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_world, GenParams};
    use crate::material::ids::{BRICK as BRICK_MAT, GRASS, PLANKS, SAND, STONE};
    use crate::rng::Rng;
    use crate::world::EditShape;

    fn small_scene() -> (World, IVec3, IVec3) {
        let mut w = World::new();
        for z in -1..1 {
            for y in -1..1 {
                for x in -1..1 {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        // floor, pillar, floating block, a cell straddling chunk borders
        w.apply_edit(1, EditShape::Box { min: IVec3::new(-32, -32, -32), max: IVec3::new(32, -28, 32) }, STONE);
        w.apply_edit(2, EditShape::Box { min: IVec3::new(2, -28, -3), max: IVec3::new(6, 10, 3) }, PLANKS);
        w.apply_edit(3, EditShape::Sphere { center: IVec3::new(10, 5, -12), radius: 4.0 }, GRASS);
        w.apply_edit(4, EditShape::Cell(IVec3::new(-1, -1, -1)), BRICK_MAT);
        w.apply_edit(5, EditShape::Box { min: IVec3::new(-20, -10, 8), max: IVec3::new(-12, -2, 16) }, SAND); // uniform brick-aligned
        (w, IVec3::splat(-32), IVec3::splat(32))
    }

    /// P03-T02: hand-picked boundary cases.
    #[test]
    fn hand_picked_cases() {
        let (w, lo, hi) = small_scene();
        // straight down onto the floor from above, negative y
        let r = raycast_reference(&w, lo, hi, Vec3::new(20.5, 20.5, 20.5), Vec3::new(0.0, -1.0, 0.0), 1000).hit().unwrap();
        assert_eq!(r.cell, IVec3::new(20, -29, 20));
        assert_eq!(r.normal, IVec3::new(0, 1, 0));
        assert!((r.t - (20.5 - (-28.0))).abs() < 1e-4);
        // axis-parallel along -x into the pillar
        let r = raycast_reference(&w, lo, hi, Vec3::new(25.5, 0.5, 0.5), Vec3::new(-1.0, 0.0, 0.0), 1000).hit().unwrap();
        assert_eq!(r.cell, IVec3::new(5, 0, 0));
        assert_eq!(r.normal, IVec3::new(1, 0, 0));
        assert!((r.t - 19.5).abs() < 1e-4);
        // start inside a solid cell
        let r = raycast_reference(&w, lo, hi, Vec3::new(3.5, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0), 1000).hit().unwrap();
        assert_eq!(r.t, 0.0);
        assert_eq!(r.normal, IVec3::ZERO);
        // empty cell adjacent to solid, moving away → hits the far wall/floor or misses, never the neighbour
        let r = raycast_reference(&w, lo, hi, Vec3::new(6.5, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0), 1000);
        assert_eq!(r, RayResult::Miss);
        // negative coordinate single cell, from outside the box diagonally
        let r = raycast_reference(&w, lo, hi, Vec3::new(-1.5, -0.5, -0.5), Vec3::new(1.0, 0.0, 0.0), 1000).hit().unwrap();
        assert_eq!(r.cell, IVec3::new(-1, -1, -1));
        assert_eq!(r.normal, IVec3::new(-1, 0, 0));
        assert!((r.t - 0.5).abs() < 1e-6);
        // same rays through the two-level GPU mirror
        let g = GpuGrid::from_world(&w, IVec3::splat(-4), IVec3::splat(8));
        for (o, d) in [
            (Vec3::new(20.5, 20.5, 20.5), Vec3::new(0.0, -1.0, 0.0)),
            (Vec3::new(25.5, 0.5, 0.5), Vec3::new(-1.0, 0.0, 0.0)),
            (Vec3::new(3.5, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(6.5, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(-1.5, -0.5, -0.5), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(-40.0, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0)),
        ] {
            assert_eq!(g.raycast(o, d, 4000), raycast_reference(&w, lo, hi, o, d, 4000), "o={o} d={d}");
        }
    }

    /// Corner tie: a ray along an exact diagonal must not loop or crack.
    #[test]
    fn diagonal_corner_ties() {
        let (w, lo, hi) = small_scene();
        let g = GpuGrid::from_world(&w, IVec3::splat(-4), IVec3::splat(8));
        for d in [Vec3::new(1.0, -1.0, 0.0), Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, -1.0, 1.0)] {
            let d = d.normalize();
            let o = Vec3::new(-10.0, 25.0, -10.0);
            let a = raycast_reference(&w, lo, hi, o, d, 4000);
            let b = g.raycast(o, d, 4000);
            assert_ne!(a, RayResult::StepLimit);
            assert_eq!(a, b);
        }
    }

    /// P03-T01: 10,000 seeded rays, two-level mirror vs independent reference.
    #[test]
    fn ten_thousand_rays_match_reference() {
        let p = GenParams { chunks: IVec3::new(3, 8, 3), ..Default::default() };
        let w = generate_world(&p);
        let dims = p.chunks * 4;
        let g = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let (lo, hi) = (IVec3::ZERO, dims * 8);
        let mut rng = Rng::new(99);
        let mut hits = 0;
        for i in 0..10_000 {
            let o = Vec3::new(rng.f32() * 140.0 - 22.0, rng.f32() * 300.0, rng.f32() * 140.0 - 22.0);
            let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.6, rng.f32() - 0.5).normalize();
            let a = raycast_reference(&w, lo, hi, o, d, 10_000);
            let b = g.raycast(o, d, 10_000);
            match (a, b) {
                (RayResult::Hit(x), RayResult::Hit(y)) => {
                    hits += 1;
                    assert_eq!(x.cell, y.cell, "ray {i}");
                    assert_eq!(x.material, y.material, "ray {i}");
                    assert_eq!(x.normal, y.normal, "ray {i}");
                    // ≤ 0.001 m = 0.01 cells
                    assert!((x.t - y.t).abs() <= 0.01, "ray {i}: {} vs {}", x.t, y.t);
                }
                (x, y) => assert_eq!(x, y, "ray {i}"),
            }
        }
        assert!(hits > 3000, "scene should be hit often, got {hits}");
    }

    /// Empty groups stay correct under edits: blocks placed in empty sky and
    /// later removed leave the same index as a fresh build, and rays through
    /// skipped groups still match the reference.
    #[test]
    fn empty_group_skip_follows_edits() {
        let p = GenParams { chunks: IVec3::new(3, 8, 3), trees: false, ..Default::default() };
        let mut w = generate_world(&p);
        let dims = p.chunks * 4;
        let mut g = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        assert!(g.empty_groups() > 0, "sky should have empty groups");
        w.drain_dirty_bricks();
        let mut rng = Rng::new(7);
        for i in 0..40u64 {
            let c = IVec3::new((rng.f32() * 96.0) as i32, 140 + (rng.f32() * 100.0) as i32, (rng.f32() * 96.0) as i32);
            w.apply_edit(i + 1, EditShape::Sphere { center: c, radius: 1.0 + rng.f32() * 5.0 }, STONE);
            if i % 3 == 2 {
                // clear some of them again
                w.apply_edit(i + 1000, EditShape::Sphere { center: c, radius: 7.0 }, AIR);
            }
            let dirty = w.drain_dirty_bricks();
            let up = g.update(&w, &dirty);
            for &(li, e) in &up.index_entries {
                assert_eq!(g.index[li as usize], e);
            }
        }
        let fresh = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        assert_eq!(g.index.iter().map(|&e| e == EMPTY_GROUP).collect::<Vec<_>>(), fresh.index.iter().map(|&e| e == EMPTY_GROUP).collect::<Vec<_>>());
        let (lo, hi) = (IVec3::ZERO, dims * 8);
        for i in 0..5_000 {
            let o = Vec3::new(rng.f32() * 140.0 - 22.0, 120.0 + rng.f32() * 180.0, rng.f32() * 140.0 - 22.0);
            let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5).normalize();
            let a = raycast_reference(&w, lo, hi, o, d, 10_000);
            let b = g.raycast(o, d, 10_000);
            match (a, b) {
                (RayResult::Hit(x), RayResult::Hit(y)) => {
                    assert_eq!((x.cell, x.normal), (y.cell, y.normal), "ray {i}");
                    assert!((x.t - y.t).abs() <= 0.01, "ray {i}");
                }
                (x, y) => assert_eq!(x, y, "ray {i}"),
            }
        }
    }

    /// P03-T03: a single-brick edit uploads only that brick + its index entry.
    #[test]
    fn local_edit_upload_is_local() {
        let p = GenParams { chunks: IVec3::new(3, 8, 3), trees: false, bridge: false, ..Default::default() };
        let mut w = generate_world(&p);
        let mut g = GpuGrid::from_world(&w, IVec3::ZERO, p.chunks * 4);
        w.drain_dirty_bricks();
        let target = IVec3::new(40, 0, 40);
        // find the surface
        let top = (0..256).rev().find(|&y| w.is_solid(target.with_y(y))).unwrap();
        let (_, cs) = w.apply_edit(1, EditShape::Cell(target.with_y(top)), AIR);
        assert_eq!(cs.bricks.len(), 1);
        let dirty = w.drain_dirty_bricks();
        let up = g.update(&w, &dirty);
        assert_eq!(up.index_entries.len(), 1);
        assert!(up.pool_ranges.len() <= 1);
        // one index entry + at most one packed record (≤ mask+header+palette+16-bit indices)
        assert!(g.uploaded_bytes_last <= 4 + (17 + 256 + 256) * 4, "{}", g.uploaded_bytes_last);
        // the mirror reflects the edit
        assert_eq!(g.material_local(target.with_y(top)), AIR);
    }

    /// P04-T01: place on each of the six faces of one block via ray picking.
    #[test]
    fn six_faces_place_only_neighbours() {
        let mut w = World::new();
        w.ensure_chunk(IVec3::ZERO);
        let c = IVec3::new(16, 16, 16);
        w.apply_edit(1, EditShape::Cell(c), STONE);
        let before = w.material_counts();
        let mut placed = std::collections::HashSet::new();
        let dirs = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
        for (i, d) in dirs.iter().enumerate() {
            let g = GpuGrid::from_world(&w, IVec3::ZERO, IVec3::splat(4));
            let o = (c + *d * 10).as_vec3() + Vec3::splat(0.5);
            let h = g.raycast(o, -d.as_vec3(), 1000).hit().unwrap();
            assert_eq!(h.cell, c);
            assert_eq!(h.normal, *d);
            let target = h.cell + h.normal;
            w.apply_edit(10 + i as u64, EditShape::Cell(target), PLANKS);
            placed.insert(target);
        }
        let after = w.material_counts();
        assert_eq!(after.get(&PLANKS).copied().unwrap_or(0), 6);
        assert_eq!(before.get(&STONE), after.get(&STONE));
        for d in dirs {
            assert!(placed.contains(&(c + d)));
        }
    }
}
