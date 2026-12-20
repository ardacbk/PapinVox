//! A brick can hold many fires. Keep exact, non-overlapping boxes of
//! dry fuel rather than filling the space between them with a new source.
//! Greedy packing runs when a brick changes, never during a pose update.

use super::*;

const N: usize = BRICK as usize;
const _: () = assert!(N == u8::BITS as usize);

/// One bit per cell, one mask per burning material on this brick.
/// Expand along x and then z to keep the horizontal faces together.
pub(super) struct Fuel {
    pub glow: Glow,
    rows: [[u8; N]; N],
}

impl Fuel {
    pub fn new(glow: Glow) -> Self {
        Self { glow, rows: [[0; N]; N] }
    }

    pub fn add(&mut self, p: IVec3) {
        self.rows[p.y as usize][p.z as usize] |= 1 << p.x;
    }

    /// Return the wet cells to the stationary light of the brick.
    pub fn quench(&mut self, cell: &impl Fn(usize) -> MaterialId, mut wet: impl FnMut(IVec3)) {
        for (y, layer) in self.rows.iter_mut().enumerate() {
            for (z, row) in layer.iter_mut().enumerate() {
                let mut bits = *row;
                while bits != 0 {
                    let x = bits.trailing_zeros() as i32;
                    bits &= bits - 1;
                    let p = IVec3::new(x, y as i32, z as i32);
                    let water = |q: IVec3| q.min_element() >= 0 && q.max_element() < BRICK && cell(cell_index_in_brick(q)) == ids::WATER;
                    if IVec3::AXES.into_iter().any(|d| water(p + d) || water(p - d)) {
                        *row &= !(1 << x);
                        wet(p);
                    }
                }
            }
        }
    }

    pub fn boxes(mut self, corner: IVec3, mut emit: impl FnMut(Wick, Vec3)) {
        for y in 0..N {
            for z in 0..N {
                while self.rows[y][z] != 0 {
                    let row = self.rows[y][z];
                    let x = row.trailing_zeros();
                    let end = x + (row >> x).trailing_ones();
                    let mask = ((1u16 << end) - (1u16 << x)) as u8;
                    let mut far = z + 1;
                    while far < N && self.rows[y][far] & mask == mask {
                        far += 1;
                    }
                    let mut top = y;
                    while top < N && self.rows[top][z..far].iter().all(|r| r & mask == mask) {
                        for r in &mut self.rows[top][z..far] {
                            *r &= !mask;
                        }
                        top += 1;
                    }
                    let lo = corner + IVec3::new(x as i32, y as i32, z as i32);
                    let hi = corner + IVec3::new(end as i32, top as i32, far as i32);
                    emit(Wick { lo: lo.as_vec3(), hi: hi.as_vec3(), height: self.glow.flame }, Vec3::from(self.glow.light));
                }
            }
        }
    }
}
