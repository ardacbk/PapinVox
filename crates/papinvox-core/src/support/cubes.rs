//! Cells by the lump: those of a cube of 4³ that are joined to each other in
//! there. A search that would go over them one by one goes from lump to lump
//! instead, some thirty cells at a time.
//!
//! The cells of a cube are one word: bit x + 4 y + 16 z. Eight are a brick.

use crate::bits::{Bits, NONE};
use crate::fasthash::FastMap;
use glam::IVec3;
use smallvec::SmallVec;

const X0: u64 = 0x1111_1111_1111_1111;
const Y0: u64 = 0x000F_000F_000F_000F;
const Z0: u64 = 0xFFFF;
const X3: u64 = X0 << 3;
const Y3: u64 = Y0 << 12;
const Z3: u64 = Z0 << 48;

/// The sides of a cube, as [`shifts`] and [`faces`] go through them.
pub(super) const SIDES: [IVec3; 6] = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Y, IVec3::Y, IVec3::NEG_Z, IVec3::Z];

/// The cells moved by one each way, without what leaves the cube.
pub(super) fn shifts(m: u64) -> [u64; 6] {
    [(m & !X0) >> 1, (m & !X3) << 1, (m & !Y0) >> 4, (m & !Y3) << 4, (m & !Z0) >> 16, (m & !Z3) << 16]
}

/// What does, in the cubes it goes to.
pub(super) fn faces(m: u64) -> [u64; 6] {
    [(m & X0) << 3, (m & X3) >> 3, (m & Y0) << 12, (m & Y3) >> 12, (m & Z0) << 48, (m & Z3) >> 48]
}

/// The cells next to `m` in the cube.
pub(super) fn grow(m: u64) -> u64 {
    shifts(m).into_iter().fold(0, |all, w| all | w)
}

/// What `from` is joined to by cells of `within`.
pub(super) fn flood(from: u64, within: u64) -> u64 {
    let mut now = from & within;
    loop {
        let next = (now | grow(now)) & within;
        if next == now {
            return now;
        }
        now = next;
    }
}

/// The corners of a brick's cubes, by 4.
pub(super) fn corners() -> impl Iterator<Item = IVec3> {
    (0..8).map(|i| IVec3::new(i & 1, i >> 1 & 1, i >> 2))
}

/// The cells of `m` in the brick's cube with corner `at` (0 or 4 each way).
#[inline]
pub(super) fn cube(m: &Bits, at: IVec3) -> u64 {
    let mut out = 0;
    for z in 0..4 {
        let w = m[(at.z + z) as usize] >> (at.x + 8 * at.y);
        // the four rows of four, eight apart, next to each other
        let rows = w & 0xF | (w >> 4) & 0xF0 | (w >> 8) & 0xF00 | (w >> 12) & 0xF000;
        out |= rows << (16 * z);
    }
    out
}

/// And back.
#[inline]
pub(super) fn from_cube(cube: u64, at: IVec3) -> Bits {
    let mut out = NONE;
    for z in 0..4 {
        let rows = cube >> (16 * z) & 0xFFFF;
        let w = rows & 0xF | (rows & 0xF0) << 4 | (rows & 0xF00) << 8 | (rows & 0xF000) << 12;
        out[(at.z + z) as usize] = w << (at.x + 8 * at.y);
    }
    out
}

/// A lump: its cells in cube `cube`.
#[derive(Clone, Copy)]
pub(super) struct Lump {
    pub cube: u32,
    pub cells: u64,
}

#[derive(Default)]
struct Cube {
    /// The cells that lumps are of, and those where a search ends.
    of: u64,
    end: u64,
    lumps: SmallVec<[u32; 2]>,
}

struct Place {
    brick: IVec3,
    /// The places next to it, once they were asked for.
    beside: [u32; 6],
}

const UNKNOWN: u32 = u32::MAX;

/// The lumps a search has come to, in the order it did. What it goes through
/// and where it ends is told by the brick: `look` is asked once for each.
#[derive(Default)]
pub(super) struct Lumps {
    pub all: Vec<Lump>,
    /// Eight for every place, as [`corners`] goes through them.
    cubes: Vec<Cube>,
    places: Vec<Place>,
    index: FastMap<IVec3, u32>,
}

impl Lumps {
    pub fn len(&self) -> usize {
        self.all.len()
    }

    /// The first of a brick's cubes.
    pub fn cubes_of(&mut self, brick: IVec3, look: &mut impl FnMut(IVec3) -> [Bits; 2]) -> u32 {
        let (places, cubes) = (&mut self.places, &mut self.cubes);
        8 * *self.index.entry(brick).or_insert_with(|| {
            let [of, end] = look(brick);
            cubes.extend(corners().map(|c| Cube { of: cube(&of, c * 4), end: cube(&end, c * 4), lumps: SmallVec::new() }));
            places.push(Place { brick, beside: [UNKNOWN; 6] });
            places.len() as u32 - 1
        })
    }

    /// The cube next to another one.
    pub fn beside(&mut self, cube: u32, side: usize, look: &mut impl FnMut(IVec3) -> [Bits; 2]) -> u32 {
        let along = 1 << (side / 2);
        if (cube & along != 0) != (side % 2 == 1) {
            return cube ^ along;
        }
        let place = &self.places[cube as usize / 8];
        let mut first = place.beside[side];
        if first == UNKNOWN {
            first = self.cubes_of(place.brick + SIDES[side], look);
            self.places[cube as usize / 8].beside[side] = first;
        }
        first + ((cube % 8) ^ along)
    }

    /// Where a search ends in a cube.
    pub fn end(&self, cube: u32) -> u64 {
        self.cubes[cube as usize].end
    }

    /// The cells of a cube that lumps are of.
    pub fn of(&self, cube: u32) -> u64 {
        self.cubes[cube as usize].of
    }

    /// The lump that the first of these cells is in, if it was come to.
    pub fn known(&self, cube: u32, cells: u64) -> Option<u32> {
        let first = cells & cells.wrapping_neg();
        self.cubes[cube as usize].lumps.iter().copied().find(|&i| self.all[i as usize].cells & first != 0)
    }

    /// The lump that the first of these cells is in.
    pub fn at(&mut self, cube: u32, cells: u64) -> u32 {
        self.known(cube, cells).unwrap_or_else(|| {
            let there = &mut self.cubes[cube as usize];
            let i = self.all.len() as u32;
            there.lumps.push(i);
            self.all.push(Lump { cube, cells: flood(cells & cells.wrapping_neg(), there.of) });
            i
        })
    }

    /// A lump's height, by 4 cells.
    pub fn height(&self, i: u32) -> i32 {
        let cube = self.all[i as usize].cube as usize;
        self.places[cube / 8].brick.y * 2 + (cube as i32 >> 1 & 1)
    }

    /// A lump's cells in their brick.
    pub fn cells(&self, i: u32) -> (IVec3, Bits) {
        let Lump { cube, cells } = self.all[i as usize];
        let corner = corners().nth(cube as usize % 8).expect("a brick has eight cubes");
        (self.places[cube as usize / 8].brick, from_cube(cells, corner * 4))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cube_is_its_cells() {
        let mut rng = crate::rng::Rng::new(9);
        let place = |i: usize| IVec3::new(i as i32 & 3, i as i32 >> 2 & 3, i as i32 >> 4);
        let bit = |m: u64, c: IVec3| (c.cmpge(IVec3::ZERO).all() && c.cmplt(IVec3::splat(4)).all()) && m >> (c.x + 4 * c.y + 16 * c.z) & 1 != 0;
        for _ in 0..200 {
            let m = rng.next_u64() & rng.next_u64();
            let within = m | rng.next_u64();
            for (way, d) in SIDES.into_iter().enumerate() {
                for i in 0..64 {
                    let c = place(i);
                    assert_eq!(shifts(m)[way] >> i & 1 != 0, bit(m, c - d));
                    assert_eq!(faces(m)[way] >> i & 1 != 0, bit(m, c - d + 4 * d), "{c} {d}");
                }
            }
            if m == 0 {
                continue;
            }
            let first = m.trailing_zeros() as usize;
            let (mut seen, mut open) = (1u64 << first, vec![place(first)]);
            while let Some(c) = open.pop() {
                for q in SIDES.map(|d| c + d).into_iter().filter(|&q| bit(within, q)) {
                    if !bit(seen, q) {
                        seen |= 1 << (q.x + 4 * q.y + 16 * q.z);
                        open.push(q);
                    }
                }
            }
            assert_eq!(flood(1 << first, within), seen);
            let brick: Bits = std::array::from_fn(|_| rng.next_u64());
            for at in corners().map(|c| c * 4) {
                let part = cube(&brick, at);
                assert!((0..64).all(|i| (part >> i & 1 != 0) == (brick[(place(i) + at).z as usize] >> ((place(i) + at).x + 8 * (place(i) + at).y) & 1 != 0)));
                assert_eq!(cube(&from_cube(part, at), at), part);
                assert_eq!(crate::bits::count(&from_cube(part, at)), part.count_ones() as usize);
            }
        }
    }
}
