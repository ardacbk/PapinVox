//! The cells of a brick as bits: a word for each of its eight layers along
//! z, with bit x + 8 y. What is asked of a brick is asked of all its cells
//! at once.

use crate::world::{MaterialId, AIR, BRICK, CELLS_PER_BRICK};
use glam::IVec3;

pub(crate) type Bits = [u64; BRICK as usize];

pub(crate) const NONE: Bits = [0; BRICK as usize];
pub(crate) const ALL: Bits = [u64::MAX; BRICK as usize];

/// Which of eight cells are `m`, a bit each.
#[inline]
pub(crate) fn same(row: &[MaterialId; 8], m: MaterialId) -> u8 {
    self::row(u64::from_le_bytes(row.map(|c| u8::from(c == m))))
}

/// Eight bytes that are 0 or 1, a bit each.
#[inline]
fn row(bytes: u64) -> u8 {
    (bytes.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// The cells of `m`.
fn alike(cells: &[MaterialId; CELLS_PER_BRICK], m: MaterialId) -> Bits {
    let layers = cells.as_chunks::<64>().0;
    std::array::from_fn(|z| {
        // (a layer at a time, which the compiler makes vectors of)
        let mut is = [0u8; 64];
        is.iter_mut().zip(&layers[z]).for_each(|(is, &c)| *is = u8::from(c == m));
        let rows = is.as_chunks::<8>().0;
        u64::from_le_bytes(std::array::from_fn(|y| row(u64::from_le_bytes(rows[y]))))
    })
}

/// The cells that are not air.
pub(crate) fn filled(cells: &[MaterialId; CELLS_PER_BRICK]) -> Bits {
    alike(cells, AIR).map(|w| !w)
}

/// Every material in a brick with its cells.
pub(crate) fn kinds(cells: &[MaterialId; CELLS_PER_BRICK]) -> impl Iterator<Item = (MaterialId, Bits)> + '_ {
    let mut left = filled(cells);
    std::iter::from_fn(move || {
        let z = left.iter().position(|&w| w != 0)?;
        let m = cells[64 * z + left[z].trailing_zeros() as usize];
        let own = alike(cells, m);
        left = less(&left, &own);
        Some((m, own))
    })
}

/// Only the cells `of` it, and air for the others.
pub(crate) fn keep(brick: &mut [MaterialId; CELLS_PER_BRICK], of: &Bits) {
    for (cells, of) in brick.chunks_exact_mut(64).zip(of).filter(|(_, of)| **of != u64::MAX) {
        cells.iter_mut().enumerate().for_each(|(i, m)| *m &= ((of >> i & 1) as MaterialId).wrapping_neg());
    }
}

/// The cells from `lo` up to `hi`, each way.
pub(crate) fn block(lo: IVec3, hi: IVec3) -> Bits {
    let row = (lo.x..hi.x).fold(0, |all, x| all | 1u64 << x);
    let layer = (lo.y..hi.y).fold(0, |all, y| all | row << (8 * y));
    std::array::from_fn(|z| if (lo.z..hi.z).contains(&(z as i32)) { layer } else { 0 })
}

/// The cells whose material passes `test` (air never does).
pub(crate) fn of(cells: &[MaterialId; CELLS_PER_BRICK], test: &dyn Fn(MaterialId) -> bool) -> Bits {
    kinds(cells).filter(|k| test(k.0)).fold(NONE, |all, k| or(&all, &k.1))
}

/// The cells of `a` that are in `b` too, those that are not, and both's.
#[inline]
pub(crate) fn and(a: &Bits, b: &Bits) -> Bits {
    std::array::from_fn(|z| a[z] & b[z])
}

#[inline]
pub(crate) fn less(a: &Bits, b: &Bits) -> Bits {
    std::array::from_fn(|z| a[z] & !b[z])
}

#[inline]
pub(crate) fn or(a: &Bits, b: &Bits) -> Bits {
    std::array::from_fn(|z| a[z] | b[z])
}

/// Do they have a cell in common?
#[inline]
pub(crate) fn meet(a: &Bits, b: &Bits) -> bool {
    any(&and(a, b))
}

#[inline]
pub(crate) fn any(cells: &Bits) -> bool {
    cells.iter().fold(0, |a, w| a | w) != 0
}

#[inline]
pub(crate) fn count(cells: &Bits) -> usize {
    cells.iter().map(|w| w.count_ones() as usize).sum()
}

/// The cells one by one, x fastest, then y, then z.
pub(crate) fn cells(of: Bits) -> impl Iterator<Item = IVec3> {
    of.into_iter().enumerate().flat_map(|(z, mut w)| {
        std::iter::from_fn(move || {
            let i = (w != 0).then(|| w.trailing_zeros() as i32)?;
            w &= w - 1;
            Some(IVec3::new(i & 7, i >> 3, z as i32))
        })
    })
}

/// The bytes of `w` laid over one another.
#[inline]
pub(crate) fn fold(w: u64) -> u64 {
    let w = w | w >> 32;
    let w = w | w >> 16;
    (w | w >> 8) & 0xFF
}

/// Which bytes of `w` hold anything, as bits.
#[inline]
pub(crate) fn rows(w: u64) -> u64 {
    // (the top bit of a byte is carried into by any of the others)
    const LOW: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    let held = (((w & LOW) + LOW) | w) >> 7 & 0x0101_0101_0101_0101;
    held.wrapping_mul(0x0102_0408_1020_4080) >> 56
}

/// The first and the last cell each way; there must be some.
pub(crate) fn span(cells: &Bits) -> (IVec3, IVec3) {
    let all = cells.iter().fold(0, |a, w| a | w);
    let layers = (0..8).fold(0, |out, z| out | u64::from(cells[z] != 0) << z);
    let along = [fold(all), rows(all), layers];
    (IVec3::from(along.map(|w| w.trailing_zeros() as i32)), IVec3::from(along.map(|w| 63 - w.leading_zeros() as i32)))
}

/// The first and the last cell each way of the cells of several bricks;
/// there must be some.
pub(crate) fn span_of(bricks: impl Iterator<Item = (IVec3, Bits)>) -> (IVec3, IVec3) {
    bricks.filter(|(_, m)| any(m)).fold((IVec3::MAX, IVec3::MIN), |(lo, hi), (b, m)| {
        let (first, last) = span(&m);
        (lo.min(b * BRICK + first), hi.max(b * BRICK + last))
    })
}

/// The first of the cells of several bricks, by z, then y, then x.
pub(crate) fn start_of(bricks: impl Iterator<Item = (IVec3, Bits)>) -> Option<IVec3> {
    let of = |(b, m): (IVec3, Bits)| Some(b * BRICK + cells(m).next()?);
    bricks.filter_map(of).min_by_key(|c| (c.z, c.y, c.x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_say_what_the_cells_do() {
        let mut rng = crate::rng::Rng::new(5);
        for round in 0..200 {
            let rare = [2, 3, 9, 60, 400][round % 5];
            let brick: [MaterialId; CELLS_PER_BRICK] =
                std::array::from_fn(|_| if rng.range_i32(0, rare) == 0 { rng.range_i32(1, 5) as MaterialId } else { AIR });
            let place = |i: usize| IVec3::new(i as i32 & 7, i as i32 >> 3 & 7, i as i32 >> 6);
            let which = |test: &dyn Fn(MaterialId) -> bool| (0..CELLS_PER_BRICK).filter(|&i| test(brick[i])).map(place).collect::<Vec<_>>();
            assert_eq!(cells(filled(&brick)).collect::<Vec<_>>(), which(&|m| m != AIR));
            assert_eq!(cells(of(&brick, &|m| m % 2 == 1)).collect::<Vec<_>>(), which(&|m| m % 2 == 1));
            for (m, own) in kinds(&brick) {
                assert_eq!(cells(own).collect::<Vec<_>>(), which(&|k| k == m));
            }
            let all = which(&|m| m != AIR);
            assert_eq!((count(&filled(&brick)), any(&filled(&brick))), (all.len(), !all.is_empty()));
            for w in filled(&brick) {
                assert_eq!(fold(w), (0..8).fold(0, |a, y| a | w >> (8 * y) & 0xFF));
                assert_eq!(rows(w), (0..8).fold(0, |a, y| a | u64::from(w >> (8 * y) & 0xFF != 0) << y));
            }
            if !all.is_empty() {
                let want = all.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), &c| (a.min(c), b.max(c)));
                assert_eq!(span(&filled(&brick)), want);
            }
        }
    }
}
