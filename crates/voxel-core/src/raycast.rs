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
use crate::world::{Brick, MaterialId, World, AIR, BRICK, CELLS_PER_BRICK};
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

// ---------------------------------------------------------------------------
// GPU layout
// ---------------------------------------------------------------------------

/// Brick index entry encoding (u32):
/// * `0`                → empty brick
/// * `UNIFORM | mat`    → whole brick is `mat`
/// * otherwise `slot+1` → mixed brick stored at pool slot `slot`
pub const UNIFORM_BIT: u32 = 0x8000_0000;
/// u32 words per pooled brick: 512 cells × u16 packed in pairs.
pub const WORDS_PER_BRICK: usize = CELLS_PER_BRICK / 2;

/// A contiguous range of words to upload (index or pool).
#[derive(Debug, Clone)]
pub struct Upload {
    pub index_entries: Vec<(u32, u32)>, // (brick linear index, entry)
    pub pool_slots: Vec<u32>,           // slots whose contents changed
    pub pool_grew: bool,
}

pub struct GpuGrid {
    /// Brick-grid origin in global brick coordinates.
    pub origin_brick: IVec3,
    /// Grid size in bricks.
    pub dims: IVec3,
    pub index: Vec<u32>,
    pub pool: Vec<u32>,
    slot_of: HashMap<u32, u32>,
    free: Vec<u32>,
    pub uploaded_bytes_last: usize,
}

impl GpuGrid {
    pub fn new(origin_brick: IVec3, dims: IVec3) -> Self {
        let n = (dims.x * dims.y * dims.z) as usize;
        Self { origin_brick, dims, index: vec![0; n], pool: Vec::new(), slot_of: HashMap::new(), free: Vec::new(), uploaded_bytes_last: 0 }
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

    pub fn slot_count(&self) -> usize {
        self.pool.len() / WORDS_PER_BRICK
    }

    /// Re-encode one global brick from the world. Returns whether pool grew.
    pub fn set_brick(&mut self, world: &World, gb: IVec3) -> Option<(u32, Option<u32>, bool)> {
        let li = self.linear(gb - self.origin_brick)?;
        let brick = world.brick(gb).cloned().unwrap_or(Brick::Empty);
        let mut grew = false;
        let (entry, slot) = match brick {
            Brick::Empty => (0, None),
            Brick::Uniform(m) => (UNIFORM_BIT | m as u32, None),
            Brick::Mixed(d) => {
                let slot = match self.slot_of.get(&li) {
                    Some(&s) => s,
                    None => {
                        let s = if let Some(s) = self.free.pop() {
                            s
                        } else {
                            let s = self.slot_count() as u32;
                            self.pool.resize(self.pool.len() + WORDS_PER_BRICK, 0);
                            grew = true;
                            s
                        };
                        self.slot_of.insert(li, s);
                        s
                    }
                };
                let base = slot as usize * WORDS_PER_BRICK;
                for i in 0..WORDS_PER_BRICK {
                    self.pool[base + i] = d[2 * i] as u32 | ((d[2 * i + 1] as u32) << 16);
                }
                (slot + 1, Some(slot))
            }
        };
        if slot.is_none() {
            // Brick no longer mixed: release its slot. Safe to reuse because
            // queue writes are ordered after in-flight GPU work that read it.
            if let Some(s) = self.slot_of.remove(&li) {
                self.free.push(s);
            }
        }
        self.index[li as usize] = entry;
        Some((li, slot, grew))
    }

    /// Apply a list of changed global bricks; returns what must be uploaded.
    pub fn update(&mut self, world: &World, bricks: &[IVec3]) -> Upload {
        let mut up = Upload { index_entries: vec![], pool_slots: vec![], pool_grew: false };
        for &b in bricks {
            if let Some((li, slot, grew)) = self.set_brick(world, b) {
                up.index_entries.push((li, self.index[li as usize]));
                if let Some(s) = slot {
                    up.pool_slots.push(s);
                }
                up.pool_grew |= grew;
            }
        }
        self.uploaded_bytes_last = up.index_entries.len() * 4 + up.pool_slots.len() * WORDS_PER_BRICK * 4;
        up
    }

    #[inline]
    fn cell_mat(&self, entry: u32, local: IVec3) -> MaterialId {
        if entry & UNIFORM_BIT != 0 {
            return (entry & 0xFFFF) as MaterialId;
        }
        let slot = entry - 1;
        let i = (local.x + local.y * 8 + local.z * 64) as usize;
        let w = self.pool[slot as usize * WORDS_PER_BRICK + i / 2];
        ((w >> ((i & 1) * 16)) & 0xFFFF) as MaterialId
    }

    /// Material at a grid-local cell (for tests).
    pub fn material_local(&self, c: IVec3) -> MaterialId {
        let b = IVec3::new(c.x.div_euclid(8), c.y.div_euclid(8), c.z.div_euclid(8));
        match self.linear(b) {
            None => AIR,
            Some(li) => {
                let e = self.index[li as usize];
                if e == 0 {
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
        assert!(up.pool_slots.len() <= 1);
        assert!(g.uploaded_bytes_last <= 4 + WORDS_PER_BRICK * 4);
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
