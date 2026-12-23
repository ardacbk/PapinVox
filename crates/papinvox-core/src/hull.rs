//! Dry cavities used by the water surface pass. This is a visual mask
//! in body-local cells. It never edits the world's water or buoyancy.
//!
//! Flood each waterline from the four open edges and the layer below.
//! The unvisited air above a floor is inside the hull. Cutting a hole
//! through the floor or side therefore admits water on the next revision.

use crate::body::VoxelBody;
use crate::world::AIR;
use glam::IVec3;

pub(crate) fn dry_cells(body: &VoxelBody) -> Vec<u32> {
    let IVec3 { x, y, z } = body.dims;
    let area = (x as usize) * (z as usize);
    let cells = body.cells.len();
    // Skip fragments, tall objects, solid boxes and sparse canopies. Even
    // the largest clipboard hull is bounded by the prefab budget.
    if x.min(z) < 3 * crate::RES || y < 2 || y > x.max(z) || body.solid == cells || body.solid < area / 2 || cells > crate::prefab::MAX_CELLS {
        return Vec::new();
    }
    let w = x as usize;
    let mut dry = Vec::new();
    let mut prev = vec![true; area];
    let mut wet = vec![false; area];
    let mut free = vec![false; area];
    let mut open = Vec::with_capacity(area);
    for layer in 0..y {
        wet.fill(false);
        for k in 0..z {
            for i in 0..x {
                let j = (i + k * x) as usize;
                free[j] = body.cells.get(IVec3::new(i, layer, k)) == AIR;
                if free[j] && (prev[j] || i == 0 || k == 0 || i == x - 1 || k == z - 1) {
                    open.push(j);
                    wet[j] = true;
                }
            }
        }
        while let Some(j) = open.pop() {
            let mut visit = |q: usize| {
                if free[q] && !wet[q] {
                    wet[q] = true;
                    open.push(q);
                }
            };
            if j % w != 0 {
                visit(j - 1);
            }
            if j % w + 1 < w {
                visit(j + 1);
            }
            if j >= w {
                visit(j - w);
            }
            if j + w < area {
                visit(j + w);
            }
        }
        for j in 0..area {
            if free[j] && !wet[j] {
                if dry.is_empty() {
                    dry.reserve(3 + cells.div_ceil(32));
                    dry.extend([x as u32, y as u32, z as u32]);
                    dry.resize(3 + cells.div_ceil(32), 0);
                }
                let bit = layer as usize * area + j;
                dry[3 + bit / 32] |= 1 << (bit % 32);
            }
        }
        std::mem::swap(&mut prev, &mut wet);
    }
    dry
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::PLANKS;
    use crate::prefab::Prefab;
    use crate::raycast::{BodyFormat, GpuGrid};

    #[test]
    fn holes_admit_water_at_their_height_and_refresh_the_index() {
        let mut p = Prefab::new(IVec3::new(45, 5, 35));
        p.cells.fill(PLANKS);
        p.fill_box(IVec3::ONE, IVec3::new(44, 5, 34), AIR);
        for format in [BodyFormat::Flat, BodyFormat::Bricks] {
            let mut grid = GpuGrid::new(IVec3::ZERO, IVec3::ONE);
            grid.body_format = format;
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
    }
}
