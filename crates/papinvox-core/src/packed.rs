//! Packed mixed-brick encoding. (The GPU's pool holds the same records laid
//! out for the rays: [`rays`].)
//!
//! Word layout (u32):
//! ```text
//! [0]              header: bits per index (0,1,2,4,8,16) | palette length << 8 | FULL
//! [1..17)          occupancy mask, bit i = cell i is not air (omitted when FULL)
//! [base..base+P)   palette, two u16 material ids per word (P = ceil(len/2))
//! [base+P..)       dense indices, 512 × bits (never straddle a word)
//! ```
//! `base` is 1 for FULL records (no air cell, mask implied) and 17 otherwise.
//! `bits == 0`  → every non-air cell is `palette[0]` (the common "air + one material" brick).
//! `bits == 16` → raw mode, the index *is* the material id (palette length 0).
//! Cell order is x + 8y + 64z. Palette order is first appearance in cell order, so
//! the encoding of a given content is unique (deterministic hashing/compare).

use crate::bits::same;
use crate::world::{MaterialId, AIR, CELLS_PER_BRICK};
use smallvec::SmallVec;

pub mod rays;

pub const HEADER_WORD: usize = 0;
pub const MASK_START: usize = 1;
pub const MASK_WORDS: usize = 16;
/// Header flag: brick has no air, the mask is omitted.
pub const FULL_BIT: u32 = 1 << 20;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedBrick {
    pub words: Box<[u32]>,
}

/// Length in words of the record starting at `words[0]`.
pub fn record_len(words: &[u32]) -> usize {
    let hdr = words[HEADER_WORD];
    let b = (hdr & 0xFF) as usize;
    let pal_len = ((hdr >> 8) & 0x1FF) as usize;
    let base = if hdr & FULL_BIT != 0 { MASK_START } else { MASK_START + MASK_WORDS };
    base + pal_len.div_ceil(2) + 16 * b
}

/// A record taken apart.
struct Parts<'a> {
    /// Bits of an index, and how many materials there are to point at (none
    /// if the indices are the materials).
    bits: usize,
    count: usize,
    /// The cells that are not air: one u64 per z slice, bit x + 8y.
    filled: [u64; 8],
    palette: &'a [u32],
    index: &'a [u32],
}

/// Result of packing a dense brick.
pub enum Packed {
    Empty,
    Uniform(MaterialId),
    Mixed(PackedBrick),
}

#[inline]
fn bits_for(k: usize) -> u32 {
    match k {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        17..=256 => 8,
        _ => 16,
    }
}

/// A one in each byte.
const ONES: u64 = 0x0101_0101_0101_0101;

/// The bits of `cells`, a byte each.
#[inline]
fn bytes(cells: u8) -> u64 {
    let bits = (u64::from(cells) * ONES) & 0x8040_2010_0804_0201;
    ((bits + 0x7F * ONES) >> 7) & ONES
}

/// Eight bytes that are less than `1 << B`, `B` bits each side by side.
#[inline]
fn narrow<const B: usize>(mut w: u64) -> u32 {
    if B < 8 {
        w = (w | w >> (8 - B)) & [0x0003_0003_0003_0003, 0x000F_000F_000F_000F, 0, 0x00FF_00FF_00FF_00FF][B - 1];
        w = (w | w >> (16 - 2 * B)) & [0x0000_000F_0000_000F, 0x0000_00FF_0000_00FF, 0, 0x0000_FFFF_0000_FFFF][B - 1];
        w |= w >> (32 - 4 * B);
    }
    w as u32
}

/// The indices of the cells (a byte each), `B` bits each, side by side in
/// words.
fn gather<const B: usize>(index: &[u64; ROWS], out: &mut [u32]) {
    match B {
        8 => out.as_chunks_mut::<2>().0.iter_mut().zip(index).for_each(|(w, &row)| *w = [row as u32, (row >> 32) as u32]),
        _ => {
            let bits = 8 * B;
            let low = if bits == 32 { u32::MAX } else { (1 << bits) - 1 };
            for (w, rows) in out.iter_mut().zip(index.chunks_exact(32 / bits)) {
                *w = rows.iter().enumerate().fold(0, |w, (j, &row)| w | (narrow::<B>(row) & low) << (j * bits));
            }
        }
    }
}

/// Rows of eight cells in a brick.
const ROWS: usize = CELLS_PER_BRICK / 8;

/// The materials the cells have by their indices, `B` bits each.
fn spread<const B: usize>(idx: &[u32], palette: &[MaterialId; 16], d: &mut [MaterialId; CELLS_PER_BRICK]) {
    for (cells, &w) in d.chunks_exact_mut(32 / B).zip(idx) {
        cells.iter_mut().enumerate().for_each(|(j, v)| *v = palette[(w >> (j * B)) as usize & ((1 << B) - 1)]);
    }
}

impl PackedBrick {
    pub fn pack(d: &[MaterialId; CELLS_PER_BRICK]) -> Packed {
        let mut palette: SmallVec<[MaterialId; 16]> = SmallVec::new();
        let mut index = [0u64; ROWS];
        let mut mask = [0u8; ROWS];
        // (rows mostly are of the material met last)
        let (mut last, mut k) = (AIR, 0);
        for ((row, index), mask) in d.as_chunks::<8>().0.iter().zip(&mut index).zip(&mut mask) {
            if *row == [AIR; 8] {
                continue;
            }
            if *row == [last; 8] {
                (*mask, *index) = (0xFF, k as u64 * ONES);
                continue;
            }
            let mut left = !same(row, AIR);
            *mask = left;
            // (with more materials than indices the ids are kept themselves)
            while left != 0 && palette.len() <= 256 {
                last = row[left.trailing_zeros() as usize];
                let cells = same(row, last);
                left &= !cells;
                k = palette.iter().position(|&p| p == last).unwrap_or_else(|| {
                    palette.push(last);
                    palette.len() - 1
                });
                *index |= bytes(cells).wrapping_mul(k as u64 & 0xFF);
            }
        }
        let any_air = mask != [0xFF; ROWS];
        if palette.is_empty() {
            return Packed::Empty;
        }
        if !any_air && palette.len() == 1 {
            return Packed::Uniform(palette[0]);
        }
        let b = bits_for(palette.len());
        let pal_len = if b == 16 { 0 } else { palette.len() };
        let base = if any_air { MASK_START + MASK_WORDS } else { MASK_START };
        let idx_start = base + pal_len.div_ceil(2);
        let mut w = vec![0u32; idx_start + 16 * b as usize];
        w[HEADER_WORD] = b | ((pal_len as u32) << 8) | if any_air { 0 } else { FULL_BIT };
        for (j, &m) in palette.iter().take(pal_len).enumerate() {
            w[base + j / 2] |= (m as u32) << ((j & 1) * 16);
        }
        if any_air {
            let words = mask.as_chunks::<4>().0.iter().map(|&rows| u32::from_le_bytes(rows));
            w[MASK_START..].iter_mut().zip(words).for_each(|(w, m)| *w = m);
        }
        let out = &mut w[idx_start..];
        match b {
            0 => {}
            1 => gather::<1>(&index, out),
            2 => gather::<2>(&index, out),
            4 => gather::<4>(&index, out),
            8 => gather::<8>(&index, out),
            _ => out.iter_mut().zip(d.as_chunks::<2>().0).for_each(|(w, &[a, b])| *w = u32::from(a) | u32::from(b) << 16),
        }
        Packed::Mixed(PackedBrick { words: w.into_boxed_slice() })
    }

    #[inline]
    pub fn get(&self, i: usize) -> MaterialId {
        decode(&self.words, i)
    }

    /// All cells, the header read once (the same cells as `get`, at a
    /// fraction of the cost: a felled tree unpacks thousands of bricks).
    pub fn unpack(&self) -> Box<[MaterialId; CELLS_PER_BRICK]> {
        let w = &self.words;
        let hdr = w[HEADER_WORD];
        let full = hdr & FULL_BIT != 0;
        let base = if full { MASK_START } else { MASK_START + MASK_WORDS };
        let b = (hdr & 0xFF) as usize;
        let pal_len = ((hdr >> 8) & 0x1FF) as usize;
        let pal = |j: usize| ((w[base + (j >> 1)] >> ((j & 1) * 16)) & 0xFFFF) as MaterialId;
        let mut d = Box::new([AIR; CELLS_PER_BRICK]);
        let idx = &w[base + pal_len.div_ceil(2)..];
        match b {
            0 => d.fill(pal(0)),
            1 | 2 | 4 => {
                let mut few = [AIR; 16];
                few.iter_mut().take(pal_len).enumerate().for_each(|(j, m)| *m = pal(j));
                match b {
                    1 => spread::<1>(idx, &few, &mut d),
                    2 => spread::<2>(idx, &few, &mut d),
                    _ => spread::<4>(idx, &few, &mut d),
                }
            }
            8 => d.iter_mut().enumerate().for_each(|(k, v)| *v = pal((idx[k / 4] >> (k % 4 * 8) & 0xFF) as usize)),
            _ => d.iter_mut().enumerate().for_each(|(k, v)| *v = (idx[k / 2] >> (k % 2 * 16) & 0xFFFF) as MaterialId),
        }
        if !full {
            for (cells, &there) in d.chunks_exact_mut(32).zip(&w[MASK_START..]) {
                if there != u32::MAX {
                    cells.iter_mut().enumerate().for_each(|(j, v)| *v &= ((there >> j & 1) as MaterialId).wrapping_neg());
                }
            }
        }
        d
    }

    pub fn bytes(&self) -> usize {
        self.words.len() * 4
    }

    /// Occupied cells (not air): one u64 per z slice, bit x + 8y.
    pub(crate) fn mask(&self) -> [u64; 8] {
        mask(&self.words)
    }

    /// Cells whose material passes `test`, as in [`Self::mask`] (air never
    /// does).
    pub(crate) fn mask_where(&self, test: &dyn Fn(MaterialId) -> bool) -> [u64; 8] {
        mask_where(&self.words, test)
    }

    /// Whether a material that passes `test` can occur in this brick, as
    /// [`Self::may_contain`].
    pub(crate) fn may_hold(&self, test: impl Fn(MaterialId) -> bool) -> bool {
        palette(&self.words).is_none_or(|mut p| p.any(test))
    }

    /// Number of ray-blocking cells (not air, not water).
    pub fn solid_count(words: &[u32]) -> u32 {
        mask_where(words, &crate::material::blocks_ray).iter().map(|w| w.count_ones()).sum()
    }

    /// Whether material `m` can occur in this brick: exact from the palette,
    /// conservatively true in raw mode.
    pub fn may_contain(&self, m: MaterialId) -> bool {
        may_contain(&self.words, m)
    }
}

/// See [`PackedBrick::mask`].
fn mask(w: &[u32]) -> [u64; 8] {
    if w[HEADER_WORD] & FULL_BIT != 0 {
        return [u64::MAX; 8];
    }
    let w = &w[MASK_START..];
    std::array::from_fn(|z| w[2 * z] as u64 | (w[2 * z + 1] as u64) << 32)
}

/// See [`PackedBrick::mask_where`].
fn mask_where(w: &[u32], test: &dyn Fn(MaterialId) -> bool) -> [u64; 8] {
    Parts::new(w).mask_where(test)
}

impl<'a> Parts<'a> {
    /// Of a record of the world.
    fn new(w: &'a [u32]) -> Self {
        let full = w[HEADER_WORD] & FULL_BIT != 0;
        Self::of(w[HEADER_WORD], mask(w), &w[if full { MASK_START } else { MASK_START + MASK_WORDS }..])
    }

    /// `rest`: the palette, the indices and what may come after.
    fn of(head: u32, filled: [u64; 8], rest: &'a [u32]) -> Self {
        let (bits, count) = ((head & 0xFF) as usize, ((head >> 8) & 0x1FF) as usize);
        let (palette, rest) = rest.split_at(count.div_ceil(2));
        Self { bits, count, filled, palette, index: &rest[..16 * bits] }
    }

    /// The `k`-th material met.
    fn named(&self, k: usize) -> MaterialId {
        (self.palette[k >> 1] >> ((k & 1) * 16)) as MaterialId
    }

    /// Of cell `i`, which is not air.
    fn material(&self, i: usize) -> MaterialId {
        if self.bits == 0 {
            return self.named(0);
        }
        let bit = i * self.bits;
        let k = self.index[bit >> 5] >> (bit & 31) & ((1u32 << self.bits) - 1);
        if self.bits == 16 {
            return k as MaterialId;
        }
        self.named(k as usize)
    }

    /// See [`PackedBrick::mask_where`].
    fn mask_where(&self, test: &dyn Fn(MaterialId) -> bool) -> [u64; 8] {
        /// Every second bit of a word, side by side.
        fn even(w: u32) -> u32 {
            let mut w = w & 0x5555_5555;
            w = (w | w >> 1) & 0x3333_3333;
            w = (w | w >> 2) & 0x0F0F_0F0F;
            w = (w | w >> 4) & 0x00FF_00FF;
            (w | w >> 8) & 0xFFFF
        }
        let (b, idx) = (self.bits, self.index);
        if b == 16 {
            let named = crate::bits::of(&std::array::from_fn(|i| self.material(i)), test);
            return std::array::from_fn(|z| named[z] & self.filled[z]);
        }
        let passes = (0..self.count).fold([0u64; 4], |mut out, k| {
            out[k >> 6] |= u64::from(test(self.named(k))) << (k & 63);
            out
        });
        if passes == [0; 4] {
            return [0; 8];
        }
        if passes.iter().map(|p| p.count_ones()).sum::<u32>() as usize == self.count {
            return self.filled;
        }
        let of = |k: usize| -> u32 {
            // the 32 cells from the 32 k-th on
            match b {
                1 => (if passes[0] & 1 != 0 { !idx[k] } else { 0 }) | if passes[0] & 2 != 0 { idx[k] } else { 0 },
                2 => {
                    let plane = |s: u32| even(idx[2 * k] >> s) | even(idx[2 * k + 1] >> s) << 16;
                    let (lo, hi) = (plane(0), plane(1));
                    (0..4).filter(|j| passes[0] >> j & 1 != 0).fold(0, |out, j| out | (if j & 1 != 0 { lo } else { !lo }) & if j & 2 != 0 { hi } else { !hi })
                }
                _ => {
                    let per = 32 / b;
                    let low = (1u32 << b) - 1;
                    (0..32).fold(0, |out, i| {
                        let j = (idx[b * k + i / per] >> (i % per * b) & low) as usize;
                        out | ((passes[j >> 6] >> (j & 63)) as u32 & 1) << i
                    })
                }
            }
        };
        std::array::from_fn(|z| self.filled[z] & (u64::from(of(2 * z)) | u64::from(of(2 * z + 1)) << 32))
    }
}

/// The materials in the brick besides air (None in raw mode).
fn palette(w: &[u32]) -> Option<impl Iterator<Item = MaterialId> + '_> {
    let hdr = w[HEADER_WORD];
    let base = if hdr & FULL_BIT != 0 { MASK_START } else { MASK_START + MASK_WORDS };
    let n = ((hdr >> 8) & 0x1FF) as usize;
    (hdr & 0xFF != 16).then(|| (0..n).map(move |k| ((w[base + (k >> 1)] >> ((k & 1) * 16)) & 0xFFFF) as MaterialId))
}

/// [`PackedBrick::may_contain`] on a raw record.
pub fn may_contain(w: &[u32], m: MaterialId) -> bool {
    let hdr = w[HEADER_WORD];
    if hdr & 0xFF == 16 {
        return true;
    }
    let base = if hdr & FULL_BIT != 0 { MASK_START } else { MASK_START + MASK_WORDS };
    let n = (((hdr >> 8) & 0x1FF) as usize).max(1);
    (0..n).any(|k| ((w[base + (k >> 1)] >> ((k & 1) * 16)) & 0xFFFF) as MaterialId == m)
}

/// Decode cell `i` from a packed record.
#[inline]
pub fn decode(w: &[u32], i: usize) -> MaterialId {
    let hdr = w[HEADER_WORD];
    let mut base = MASK_START;
    if hdr & FULL_BIT == 0 {
        if (w[MASK_START + (i >> 5)] >> (i & 31)) & 1 == 0 {
            return AIR;
        }
        base += MASK_WORDS;
    }
    let b = hdr & 0xFF;
    if b == 0 {
        return (w[base] & 0xFFFF) as MaterialId;
    }
    let pal_len = ((hdr >> 8) & 0x1FF) as usize;
    let idx_start = base + pal_len.div_ceil(2);
    let bit = i * b as usize;
    let idx = (w[idx_start + (bit >> 5)] >> (bit & 31)) & ((1u32 << b) - 1);
    if b == 16 {
        return idx as MaterialId;
    }
    ((w[base + (idx as usize >> 1)] >> ((idx & 1) * 16)) & 0xFFFF) as MaterialId
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn roundtrip(d: &[MaterialId; CELLS_PER_BRICK]) {
        if let Packed::Mixed(p) = PackedBrick::pack(d) {
            assert_eq!(&*p.unpack(), d, "unpack");
            for k in 2..5 {
                let test = |m: MaterialId| m % k == 1;
                assert_eq!(p.mask_where(&test), crate::bits::of(d, &test), "every {k}th");
            }
        }
        match PackedBrick::pack(d) {
            Packed::Empty => assert!(d.iter().all(|&m| m == AIR)),
            Packed::Uniform(m) => assert!(d.iter().all(|&v| v == m)),
            Packed::Mixed(p) => {
                for (i, &m) in d.iter().enumerate() {
                    assert_eq!(p.get(i), m, "cell {i}");
                }
                assert_eq!(&*p.unpack(), d);
            }
        }
    }

    /// Every bit width (0,1,2,4,8,16/raw) round-trips exactly.
    #[test]
    fn all_widths_roundtrip() {
        let mut rng = Rng::new(5);
        for k in [1usize, 2, 3, 4, 5, 16, 17, 200, 256, 300, 511] {
            let mut d = [AIR; CELLS_PER_BRICK];
            for (i, v) in d.iter_mut().enumerate() {
                if !rng.next_u32().is_multiple_of(4) || i < k {
                    *v = 1 + ((if i < k { i } else { rng.next_u32() as usize }) % k) as MaterialId;
                }
            }
            roundtrip(&d);
        }
        roundtrip(&[AIR; CELLS_PER_BRICK]);
        roundtrip(&[7; CELLS_PER_BRICK]);
        let mut full2 = [3; CELLS_PER_BRICK];
        full2[100] = 9; // no air, two materials
        roundtrip(&full2);
    }

    /// The form for the rays holds the same cells and knows its length. Its
    /// masks say of every block which cells are not air, and where there is
    /// water, which are neither.
    #[test]
    fn records_for_rays_hold_the_same_by_blocks() {
        use crate::material::{blocks_ray, ids::WATER};
        let mut rng = Rng::new(9);
        for (k, air) in [(1, true), (2, false), (2, true), (4, true), (12, false), (12, true), (300, true)] {
            for wet in [true, false] {
                let mut d = [AIR; CELLS_PER_BRICK];
                for (i, v) in d.iter_mut().enumerate() {
                    let j = if i < k { i } else { rng.next_u32() as usize % k };
                    // (the first of them is the water)
                    let m = if j == 0 { WATER } else { WATER + j as MaterialId };
                    *v = if air && i >= k && rng.next_u32().is_multiple_of(3) { AIR } else { m + MaterialId::from(!wet) };
                }
                let Packed::Mixed(p) = PackedBrick::pack(&d) else { panic!("{k} materials, air {air}") };
                let mut w = vec![];
                rays::encode(&p.words, &mut w);
                let what = format!("{k} materials, air {air}, water {wet}");
                w.push(0xDEAD_BEEF); // (another record follows it in the pool)
                assert_eq!(rays::len(&w), w.len() - 1, "{what}");
                assert!((0..CELLS_PER_BRICK).all(|i| rays::cell(&w, i) == d[i]), "{what}");
                assert_eq!(rays::blocking(&w), crate::bits::of(&d, &blocks_ray), "{what}");
                assert_eq!(w[HEADER_WORD] >> rays::DENSITY_SHIFT, PackedBrick::solid_count(&p.words), "{what}");
                let entry = rays::entry(76, w[HEADER_WORD]);
                assert_eq!((entry & rays::ENTRY_AT, entry & rays::ENTRY_FULL != 0), (77, !air), "{what}");
                let watery = entry & rays::ENTRY_WET != 0;
                // (with more than 256 materials there may be water in any)
                assert!(watery == wet || k > 256, "{what}");
                let there = |mask: usize, i: usize| {
                    let (x, y, z) = (i % 8, i / 8 % 8, i / 64);
                    let word = w[1 + 16 * mask + 2 * (x / 4 + 2 * (y / 4) + 4 * (z / 4)) + z / 2 % 2];
                    word >> (x % 4 + 8 * (y % 4) + 4 * (z % 2)) & 1 != 0
                };
                assert!(!air || (0..CELLS_PER_BRICK).all(|i| there(0, i) == (d[i] != AIR)), "{what}");
                assert!(!watery || (0..CELLS_PER_BRICK).all(|i| there(usize::from(air), i) == (d[i] != AIR && d[i] != WATER)), "{what}");
            }
        }
    }

    #[test]
    fn two_material_brick_is_small() {
        let mut d = [AIR; CELLS_PER_BRICK];
        for v in d.iter_mut().take(200) {
            *v = 4;
        }
        match PackedBrick::pack(&d) {
            Packed::Mixed(p) => assert_eq!(p.bytes(), 18 * 4),
            _ => panic!("expected mixed"),
        }
        // solid stone/dirt brick: no mask, 1-bit indices → header + palette + 16 words
        let mut d = [1; CELLS_PER_BRICK];
        for v in d.iter_mut().skip(300) {
            *v = 2;
        }
        match PackedBrick::pack(&d) {
            Packed::Mixed(p) => {
                assert_eq!(p.bytes(), 18 * 4);
                assert_ne!(p.words[HEADER_WORD] & FULL_BIT, 0);
            }
            _ => panic!("expected mixed"),
        }
    }
}
