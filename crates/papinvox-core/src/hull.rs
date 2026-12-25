//! Dry cavities used by the water surface pass. This is a visual mask
//! in body-local cells. It never edits the world's water or buoyancy.
//!
//! Flood each waterline from the four open edges and the layer below.
//! The unvisited air above a floor is inside the hull. Cutting a hole
//! through the floor or side therefore admits water on the next revision.

use crate::bits::filled;
use crate::body::VoxelBody;
use crate::world::BRICK;
use glam::IVec3;

/// The size of the body, then a bit for each of its cells (x fastest, then
/// z, then y). Empty where nothing in it stays dry.
pub(crate) fn dry_cells(body: &VoxelBody) -> Vec<u32> {
    let IVec3 { x, y, z } = body.dims;
    let area = (x as usize) * (z as usize);
    let cells = body.cells.len();
    // Skip fragments, tall objects, solid boxes and sparse canopies. Even
    // the largest clipboard hull is bounded by the prefab budget.
    if x.min(z) < 3 * crate::RES || y < 2 || y > x.max(z) || body.solid == cells || body.solid < area / 2 || cells > crate::prefab::MAX_CELLS {
        return Vec::new();
    }
    let (across, rows) = (x as usize, z as usize);
    let words = across.div_ceil(64);
    // a row of cells, and its two ends
    let whole: Vec<u64> = (0..words).map(|k| u64::MAX >> (64 * (k + 1)).saturating_sub(across)).collect();
    let mut ends = vec![0; words];
    ends[0] = 1;
    ends[words - 1] |= 1 << ((across - 1) % 64);
    let rim: Vec<u64> = (0..rows).flat_map(|r| if r == 0 || r + 1 == rows { &whole } else { &ends }).copied().collect();
    // the water in the layer below
    let mut below = whole.repeat(rows);
    let mut dry = Vec::new();
    for low in (0..y).step_by(BRICK as usize) {
        let layers = open_air(body, low, &whole);
        for (free, layer) in layers.chunks_exact(rows * words).zip(low as usize..y as usize) {
            let mut wet: Vec<u64> = free.iter().zip(&below).zip(&rim).map(|((f, b), r)| f & (b | r)).collect();
            if wet != free {
                flood(free, &mut wet, words);
                for (i, left) in free.iter().zip(&wet).map(|(f, w)| f & !w).enumerate().filter(|d| d.1 != 0) {
                    if dry.is_empty() {
                        dry.extend([x as u32, y as u32, z as u32]);
                        dry.resize(3 + cells.div_ceil(32), 0);
                    }
                    mark(&mut dry[3..], layer * area + i / words * across + i % words * 64, left);
                }
            }
            below = wet;
        }
    }
    dry
}

/// The air in the brick-high slice of the body from `low` up: layer by
/// layer, row by row along x, with a bit for each cell. `whole` is a row of
/// nothing but air.
fn open_air(body: &VoxelBody, low: i32, whole: &[u64]) -> Vec<u64> {
    let (words, rows) = (whole.len(), body.dims.z as usize);
    let mut free = whole.repeat(rows * BRICK as usize);
    for at in (0..body.dims.z).step_by(BRICK as usize).flat_map(|z| (0..body.dims.x).step_by(BRICK as usize).map(move |x| IVec3::new(x, low, z))) {
        let Some(brick) = body.cells.brick(at) else { continue };
        for (slice, r) in filled(brick).into_iter().zip(at.z as usize..rows) {
            for (y, eight) in slice.to_le_bytes().into_iter().enumerate() {
                free[(y * rows + r) * words + at.x as usize / 64] &= !(u64::from(eight) << (at.x % 64));
            }
        }
    }
    free
}

/// Let the `wet` cells of a layer spread through the `free` ones, rows of
/// `words` each.
fn flood(free: &[u64], wet: &mut [u64], words: usize) {
    let rows = free.len() / words;
    for r in 0..rows {
        along(&free[r * words..][..words], &mut wet[r * words..][..words]);
    }
    loop {
        let mut spread = false;
        // over to row `r` from the one beside it
        let mut over = |from: usize, r: usize| {
            let mut came = 0;
            for k in 0..words {
                let new = free[r * words + k] & wet[from * words + k] & !wet[r * words + k];
                wet[r * words + k] |= new;
                came |= new;
            }
            if came != 0 {
                along(&free[r * words..][..words], &mut wet[r * words..][..words]);
                spread = true;
            }
        };
        (1..rows).for_each(|r| over(r - 1, r));
        (1..rows).rev().for_each(|r| over(r, r - 1));
        if !spread {
            return;
        }
    }
}

/// The same within a row. A sum carries from a wet cell through all the free
/// ones after it at once.
fn along(free: &[u64], wet: &mut [u64]) {
    let carry_on = |f: u64, w: u64, carry: &mut bool| {
        let (sum, a) = f.overflowing_add(w);
        let (sum, b) = sum.overflowing_add(u64::from(*carry));
        *carry = a | b;
        w | (f ^ sum) & f
    };
    let mut carry = false;
    for (f, w) in free.iter().zip(&mut *wet) {
        *w = carry_on(*f, *w, &mut carry);
    }
    let mut carry = false;
    for (f, w) in free.iter().zip(wet).rev() {
        *w = carry_on(f.reverse_bits(), w.reverse_bits(), &mut carry).reverse_bits();
    }
}

/// Set the `bits` from bit `at` of `out` on.
fn mark(out: &mut [u32], at: usize, bits: u64) {
    let bits = u128::from(bits) << (at % 32);
    // (past the end there are none)
    for (word, shift) in out[at / 32..].iter_mut().zip([0, 32, 64]) {
        *word |= (bits >> shift) as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::PLANKS;
    use crate::prefab::Prefab;
    use crate::raycast::GpuGrid;
    use crate::world::AIR;

    #[test]
    fn holes_admit_water_at_their_height_and_refresh_the_index() {
        let mut p = Prefab::new(IVec3::new(45, 5, 35));
        p.cells.fill(PLANKS);
        p.fill_box(IVec3::ONE, IVec3::new(44, 5, 34), AIR);
        let mut grid = GpuGrid::new(IVec3::ZERO, IVec3::ONE);
        let mut hull = p.clone();
        for (rev, opening) in [5, 3, 1, 0].into_iter().enumerate() {
            hull.set(IVec3::new(22, opening, 0), AIR);
            if opening == 0 {
                hull.set(IVec3::new(22, 0, 17), AIR);
            }
            let mut body = VoxelBody::from_world_cells(22, &hull.cells_at(IVec3::ZERO));
            body.revision = rev as u64;
            grid.set_bodies(&[body]);
            let off = grid.body_slots[0].dry_offset;
            if opening <= 1 {
                assert_eq!(off, None);
            } else {
                let at = off.unwrap() as usize - grid.groups.len();
                assert_eq!(&grid.body_index[at..at + 3], &[45, 5, 35]);
                for y in 0..5 {
                    let bit = y * 45 * 35 + 17 * 45 + 22;
                    let marked = grid.body_index[at + 3 + bit / 32] & (1 << (bit % 32)) != 0;
                    assert_eq!(marked, y > 0 && y < opening as usize);
                }
            }
        }
    }

    /// Cell by cell, from one to the next.
    fn one_by_one(p: &Prefab, size: IVec3) -> Vec<IVec3> {
        let cells = |y: i32| (0..size.z).flat_map(move |z| (0..size.x).map(move |x| IVec3::new(x, y, z)));
        let mut wet = std::collections::HashSet::new();
        for y in 0..size.y {
            let rim = |c: IVec3| c.x == 0 || c.z == 0 || c.x == size.x - 1 || c.z == size.z - 1;
            let mut open: Vec<IVec3> = cells(y).filter(|&c| p.get(c) == AIR && (y == 0 || rim(c) || wet.contains(&(c - IVec3::Y)))).collect();
            while let Some(c) = open.pop() {
                if wet.insert(c) {
                    let next = [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z].map(|d| c + d);
                    open.extend(next.iter().filter(|n| n.x >= 0 && n.z >= 0 && n.x < size.x && n.z < size.z && p.get(**n) == AIR));
                }
            }
        }
        (0..size.y).flat_map(cells).filter(|c| p.get(*c) == AIR && !wet.contains(c)).collect()
    }

    /// Water finds its way round walls and through gaps, whatever the size.
    #[test]
    fn a_maze_stays_dry_where_no_way_leads() {
        let mut rng = crate::rng::Rng::new(9);
        let (mut some, mut none) = (0, 0);
        for round in 0..60 {
            let size = IVec3::new([40, 64, 65, 130, 200][round % 5], [9, 16, 21][round % 3], [37, 48, 70][round % 3]);
            let mut p = Prefab::new(size);
            p.fill_box(IVec3::ZERO, IVec3::new(size.x, 1, size.z), PLANKS);
            for _ in 0..40 {
                let at = IVec3::new(rng.range_i32(0, size.x), 1, rng.range_i32(0, size.z));
                let along = if rng.range_i32(0, 2) == 0 { IVec3::X } else { IVec3::Z };
                let to = (at + along * rng.range_i32(5, 90) + IVec3::ONE + IVec3::Y * rng.range_i32(2, 20)).min(size);
                p.fill_box(at, to, PLANKS);
            }
            for _ in 0..6 {
                let at = IVec3::new(rng.range_i32(0, size.x), rng.range_i32(0, 5), rng.range_i32(0, size.z));
                p.fill_box(at, (at + IVec3::splat(2)).min(size), AIR);
            }
            // (its box is all of `size`)
            p.set(IVec3::ZERO, PLANKS);
            p.set(size - IVec3::ONE, PLANKS);
            let dry = dry_cells(&VoxelBody::from_world_cells(1, &p.cells_at(IVec3::ZERO)));
            let bits =
                dry.get(3..).unwrap_or(&[]).iter().enumerate().flat_map(|(i, w)| (0..32).filter(move |b| w >> b & 1 != 0).map(move |b| (32 * i + b) as i32));
            let found: Vec<IVec3> = bits.map(|b| IVec3::new(b % size.x, b / (size.x * size.z), b / size.x % size.z)).collect();
            let want = one_by_one(&p, size);
            assert_eq!(found, want, "round {round}, {size}");
            *if want.is_empty() { &mut none } else { &mut some } += 1;
        }
        assert!(some > 10 && none > 0, "{some} hold some air, {none} none");
    }
}
