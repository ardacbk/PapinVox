//! Packed mixed-brick encoding, shared bit-for-bit by the CPU world and the GPU pool.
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

use crate::world::{MaterialId, AIR, CELLS_PER_BRICK};

pub const HEADER_WORD: usize = 0;
pub const MASK_START: usize = 1;
pub const MASK_WORDS: usize = 16;
/// Header flag: brick has no air, the mask is omitted.
pub const FULL_BIT: u32 = 1 << 20;
/// GPU copies only: header bits 21..30 hold the number of ray-blocking cells
/// (0..512), the brick's density for distant, pre-filtered shading. The world's
/// own records leave them zero; decoding ignores them.
pub const DENSITY_SHIFT: u32 = 21;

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

/// The indices of the cells, `B` bits each, side by side in words.
fn gather<const B: usize>(index: &[u8; CELLS_PER_BRICK], out: &mut [u32]) {
    for (w, cells) in out.iter_mut().zip(index.chunks_exact(32 / B)) {
        *w = cells.iter().enumerate().fold(0, |w, (j, &k)| w | u32::from(k) << (j * B));
    }
}

/// The materials the cells have by their indices, `B` bits each.
fn spread<const B: usize>(idx: &[u32], palette: &[MaterialId; 16], d: &mut [MaterialId; CELLS_PER_BRICK]) {
    for (cells, &w) in d.chunks_exact_mut(32 / B).zip(idx) {
        cells.iter_mut().enumerate().for_each(|(j, v)| *v = palette[(w >> (j * B)) as usize & ((1 << B) - 1)]);
    }
}

impl PackedBrick {
    pub fn pack(d: &[MaterialId; CELLS_PER_BRICK]) -> Packed {
        let mut palette: Vec<MaterialId> = Vec::with_capacity(8);
        let mut index = [0u8; CELLS_PER_BRICK];
        let mut mask = [0u32; MASK_WORDS];
        // (cells mostly are what the one before them is)
        let (mut last, mut k) = (AIR, 0);
        for (r, row) in d.as_chunks::<8>().0.iter().enumerate() {
            let at = 8 * r;
            if *row == [AIR; 8] {
                continue;
            }
            if *row == [last; 8] {
                mask[at >> 5] |= 0xFF << (at & 31);
                index[at..at + 8].fill(k as u8);
                continue;
            }
            for (i, &m) in (at..).zip(row).filter(|c| *c.1 != AIR) {
                mask[i >> 5] |= 1 << (i & 31);
                if m != last && palette.len() <= 256 {
                    last = m;
                    k = palette.iter().position(|&p| p == m).unwrap_or_else(|| {
                        palette.push(m);
                        palette.len() - 1
                    });
                }
                index[i] = k as u8;
            }
        }
        let any_air = mask != [u32::MAX; MASK_WORDS];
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
            w[MASK_START..MASK_START + MASK_WORDS].copy_from_slice(&mask);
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
        if self.words[HEADER_WORD] & FULL_BIT != 0 {
            return [u64::MAX; 8];
        }
        let w = &self.words[MASK_START..];
        std::array::from_fn(|z| w[2 * z] as u64 | (w[2 * z + 1] as u64) << 32)
    }

    /// Cells whose material passes `test`, as in [`Self::mask`] (air never
    /// does).
    pub(crate) fn mask_where(&self, test: &dyn Fn(MaterialId) -> bool) -> [u64; 8] {
        /// Every second bit of a word, side by side.
        fn even(w: u32) -> u32 {
            let mut w = w & 0x5555_5555;
            w = (w | w >> 1) & 0x3333_3333;
            w = (w | w >> 2) & 0x0F0F_0F0F;
            w = (w | w >> 4) & 0x00FF_00FF;
            (w | w >> 8) & 0xFFFF
        }
        let filled = self.mask();
        let w = &self.words;
        let hdr = w[HEADER_WORD];
        let b = (hdr & 0xFF) as usize;
        let Some(palette) = self.palette() else {
            return crate::field::hew::bits_of(&self.unpack(), &|m| m != AIR && test(m));
        };
        let passes = palette.enumerate().fold([0u64; 4], |mut out, (k, m)| {
            out[k >> 6] |= u64::from(test(m)) << (k & 63);
            out
        });
        let n = ((hdr >> 8) & 0x1FF) as usize;
        if passes == [0; 4] {
            return [0; 8];
        }
        if passes.iter().map(|p| p.count_ones()).sum::<u32>() as usize == n {
            return filled;
        }
        let base = if hdr & FULL_BIT != 0 { MASK_START } else { MASK_START + MASK_WORDS };
        let idx = &w[base + n.div_ceil(2)..];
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
        std::array::from_fn(|z| filled[z] & (u64::from(of(2 * z)) | u64::from(of(2 * z + 1)) << 32))
    }

    /// The materials in the brick besides air (None in raw mode).
    pub(crate) fn palette(&self) -> Option<impl Iterator<Item = MaterialId> + '_> {
        let w = &self.words;
        let hdr = w[HEADER_WORD];
        let base = if hdr & FULL_BIT != 0 { MASK_START } else { MASK_START + MASK_WORDS };
        let n = ((hdr >> 8) & 0x1FF) as usize;
        (hdr & 0xFF != 16).then(|| (0..n).map(move |k| ((w[base + (k >> 1)] >> ((k & 1) * 16)) & 0xFFFF) as MaterialId))
    }

    /// Number of ray-blocking cells (not air, not water).
    pub fn solid_count(words: &[u32]) -> u32 {
        use crate::material::{is_water, WATERS};
        let hdr = words[HEADER_WORD];
        let filled = if hdr & FULL_BIT != 0 { CELLS_PER_BRICK as u32 } else { words[MASK_START..MASK_START + MASK_WORDS].iter().map(|w| w.count_ones()).sum() };
        if !WATERS.into_iter().any(|m| may_contain(words, m)) {
            return filled;
        }
        // With one palette entry every occupied cell is water.
        if hdr & 0xFF == 0 {
            return 0;
        }
        filled - (0..CELLS_PER_BRICK).filter(|&i| is_water(decode(words, i))).count() as u32
    }

    /// A copy of the record with its density in the header (see [`DENSITY_SHIFT`]).
    pub fn with_density(words: &[u32]) -> Box<[u32]> {
        let mut w: Box<[u32]> = words.into();
        Self::set_density(&mut w);
        w
    }

    pub(crate) fn set_density(words: &mut [u32]) {
        words[HEADER_WORD] = (words[HEADER_WORD] & !(0x3FF << DENSITY_SHIFT)) | (Self::solid_count(words) << DENSITY_SHIFT);
    }

    /// Whether material `m` can occur in this brick: exact from the palette,
    /// conservatively true in raw mode.
    pub fn may_contain(&self, m: MaterialId) -> bool {
        may_contain(&self.words, m)
    }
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

/// Decode cell `i` from a packed record (identical to the WGSL `cell_mat`).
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
                assert_eq!(p.mask_where(&test), crate::field::hew::bits_of(d, &|m| m != AIR && test(m)), "every {k}th");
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
