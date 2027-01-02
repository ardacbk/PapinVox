//! A brick record as the rays read it: the pool on the GPU holds these.
//!
//! A ray asks a brick for a block of 4x4x4 cells at a time, so the masks are
//! laid out by blocks, two words that lie side by side each. What decides
//! which of them it needs is in the brick's entry ([`entry`]): it has not to
//! wait for the header first.
//! ```text
//! [0]     header: as in the world's record, with WET, TURF, STILL and the density
//! [+16]   the cells that are not air, by blocks (omitted when FULL)
//! [+16]   the cells that are neither air nor water, likewise (if WET)
//! [+P]    palette, as in the world's record
//! [..]    indices, likewise
//! ```
//! Block `(x, y, z)` of the eight has words `2(x + 2y + 4z)` and the next;
//! the first is of its layers z = 0 and 1, the other of 2 and 3; cell
//! `(x, y, z)` of the block is bit `x + 8y + 4(z & 1)`.

use super::{may_contain, palette, Parts, FULL_BIT, HEADER_WORD, MASK_START, MASK_WORDS};
use crate::material::{
    blocks_ray, holds_still,
    ids::{GRASS, WATER},
};
use crate::world::{MaterialId, AIR};

/// Header bits 21..30 hold the number of ray-blocking cells (0..512), the
/// brick's density for distant, pre-filtered shading.
pub const DENSITY_SHIFT: u32 = 21;
/// Header flag: there is water in the brick, and a second mask. Rays cross
/// water by it as they cross air by the first.
pub const WET_BIT: u32 = 1 << 17;
/// Header flag: some cell is turf (`ids::GRASS`), on which blades may stand.
pub const TURF_BIT: u32 = 1 << 18;
/// Header flag: some cell holds its place in the wind
/// (`material::holds_still`), and the plants round it with it.
pub const STILL_BIT: u32 = 1 << 19;

/// Flags in the entry of a brick with a record: its header's FULL and WET.
pub const ENTRY_FULL: u32 = 1 << 30;
pub const ENTRY_WET: u32 = 1 << 29;
/// The rest of such an entry: one more than where the record is in the pool.
pub const ENTRY_AT: u32 = ENTRY_WET - 1;

/// The entry of a brick whose record, with the header `head`, is at word `at`
/// of the pool.
pub fn entry(at: u32, head: u32) -> u32 {
    let flag = |bit: u32, flag: u32| if head & bit != 0 { flag } else { 0 };
    (at + 1) | flag(FULL_BIT, ENTRY_FULL) | flag(WET_BIT, ENTRY_WET)
}

/// Quads of cells of slice `z` (bit x + 8y), those of block (`x`, `y`).
fn quads(slice: u64, x: usize, y: usize) -> u32 {
    (slice >> (32 * y + 4 * x)) as u32 & 0x0F0F_0F0F
}

/// A mask (one u64 a z slice, bit x + 8y) by blocks.
fn by_blocks(mask: &[u64; 8]) -> [u32; MASK_WORDS] {
    std::array::from_fn(|i| {
        let (x, y, z) = (i / 2 % 2, i / 4 % 2, i / 8 * 4 + i % 2 * 2);
        quads(mask[z], x, y) | quads(mask[z + 1], x, y) << 4
    })
}

/// The other way round.
fn by_slices(blocks: &[u32]) -> [u64; 8] {
    std::array::from_fn(|z| {
        let quads = |x: usize, y: usize| u64::from(blocks[2 * (x + 2 * y + 4 * (z / 4)) + z / 2 % 2] >> (4 * (z % 2)) & 0x0F0F_0F0F);
        (quads(0, 0) | quads(1, 0) << 4) | (quads(0, 1) | quads(1, 1) << 4) << 32
    })
}

/// Put the world's record `words` in this form at the end of `out`.
pub fn encode(words: &[u32], out: &mut Vec<u32>) {
    let parts = Parts::new(words);
    let solid: u32 = parts.mask_where(&blocks_ray).iter().map(|z| z.count_ones()).sum();
    let wet = may_contain(words, WATER);
    let still = palette(words).is_none_or(|mut p| p.any(holds_still));
    let flag = |bit: u32, set: bool| if set { bit } else { 0 };
    let flags = flag(WET_BIT, wet) | flag(TURF_BIT, may_contain(words, GRASS)) | flag(STILL_BIT, still);
    out.push(words[HEADER_WORD] | solid << DENSITY_SHIFT | flags);
    if words[HEADER_WORD] & FULL_BIT == 0 {
        out.extend(by_blocks(&parts.filled));
    }
    if wet {
        out.extend(by_blocks(&parts.mask_where(&|m| m != WATER)));
    }
    out.extend_from_slice(parts.palette);
    out.extend_from_slice(parts.index);
}

/// The record at the start of `w`, taken apart.
fn parts(w: &[u32]) -> Parts<'_> {
    let head = w[HEADER_WORD];
    let full = head & FULL_BIT != 0;
    let filled = if full { [u64::MAX; 8] } else { by_slices(&w[MASK_START..]) };
    let masks = usize::from(!full) + usize::from(head & WET_BIT != 0);
    Parts::of(head, filled, &w[MASK_START + masks * MASK_WORDS..])
}

/// Length in words of the record at the start of `w`.
pub fn len(w: &[u32]) -> usize {
    let p = parts(w);
    MASK_START + MASK_WORDS * (usize::from(w[HEADER_WORD] & FULL_BIT == 0) + usize::from(w[HEADER_WORD] & WET_BIT != 0)) + p.palette.len() + p.index.len()
}

/// Cell `i` (x + 8y + 64z) of the record at the start of `w`.
pub fn cell(w: &[u32], i: usize) -> MaterialId {
    let p = parts(w);
    if p.filled[i / 64] >> (i % 64) & 1 == 0 {
        return AIR;
    }
    p.material(i)
}

/// The cells that block rays, one u64 a z slice, bit x + 8y.
pub(crate) fn blocking(w: &[u32]) -> [u64; 8] {
    parts(w).mask_where(&blocks_ray)
}
