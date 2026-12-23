//! What the land leaves open for water: the upright spans of a 10 cm
//! column, and the openings between two columns side by side.
//!
//! An opening is read along the eight lanes that join the middles of the
//! two columns. A wall one cell thick crosses the lanes of exactly one pair
//! of columns wherever in them it stands, so it always holds water back.
//! The cells of a column behind such a wall belong to the column next door.

use crate::fasthash::FastMap;
use crate::material::blocks_ray;
use crate::material::ids::WATER;
use crate::world::{Brick, ChangeSet, Chunk, World, BRICK, BRICKS_PER_AXIS};
use glam::IVec3;

/// The top of a span under the open sky.
pub(crate) const SKY: i32 = i32::MAX / 4;
/// Open cells (of 64) a layer needs to let water stand in it.
const OPEN: u32 = 12;
/// Free lanes (of 8) an opening needs.
const LANES: u32 = 2;
/// Layers over its foot whose cells tell a span's cross-section.
const FOOT: i32 = 2 * BRICK;

/// A column of bricks, by brick coordinates.
pub(crate) type Column = (i32, i32);

/// The four neighbours: axis (0: x, 1: z) and side (-1, 1).
pub(crate) const SIDES: [(usize, i32); 4] = [(0, -1), (0, 1), (1, -1), (1, 1)];

pub(crate) fn beside(c: Column, (axis, side): (usize, i32)) -> Column {
    if axis == 0 {
        (c.0 + side, c.1)
    } else {
        (c.0, c.1 + side)
    }
}

/// The solid cells of a brick, or why there are none to read.
enum Rock {
    Bits([u64; 8]),
    /// Nothing is loaded there, and there is land under it.
    Sky,
    /// Not loaded.
    Unknown,
}

/// A brick as water finds it.
struct Seen {
    at: IVec3,
    /// Cells closed to its column: the solid ones and the ones cut off.
    closed: [u64; 8],
    /// Open cells cut off from the middle by a wall right across the brick,
    /// by the side they lie on (see [`SIDES`]).
    cut: Option<[[u64; 8]; 4]>,
    loaded: bool,
}

/// Reads the land of columns, keeping the last few bricks that are neither
/// free nor full.
pub(crate) struct Ground<'a> {
    world: &'a World,
    /// The chunk looked at last.
    chunk: (IVec3, Land<'a>),
    seen: Box<[Option<Seen>; 64]>,
    /// What was there before a change, by brick.
    before: FastMap<IVec3, Was>,
}

/// What there is of the land in a chunk.
#[derive(Clone, Copy)]
enum Land<'a> {
    Loaded(&'a Chunk),
    /// Not loaded, for there is nothing in it: over all land, or under it.
    Sky,
    Rock,
    /// Not loaded, nor anything over or under it.
    Unknown,
}

/// Cells of a brick that a change wrote, and which of them were solid and
/// which water before it.
#[derive(Clone, Copy, Default)]
struct Was {
    changed: [u64; 8],
    solid: [u64; 8],
    wet: [u64; 8],
}

/// First cells along x of the rows of a brick word.
const LOW: u64 = 0x0101_0101_0101_0101;

/// The cells of a brick word in the layers `lo..hi`.
pub(crate) fn layers(lo: i32, hi: i32) -> u64 {
    let (lo, hi) = (lo.max(0), hi.min(BRICK));
    if hi <= lo {
        0
    } else {
        u64::MAX >> (8 * (BRICK - hi + lo)) << (8 * lo)
    }
}

/// The cells of a brick word at `lo..hi` along x.
pub(crate) fn lanes(lo: i32, hi: i32) -> u64 {
    let (lo, hi) = (lo.max(0), hi.min(BRICK));
    if hi <= lo {
        0
    } else {
        (0xFF >> (BRICK - hi + lo) << lo) * LOW
    }
}

/// The open cells of a brick that a wall cuts off from its middle.
fn cut_off(solid: &[u64; 8]) -> Option<[[u64; 8]; 4]> {
    if *solid == [0; 8] || *solid == [u64::MAX; 8] {
        return None;
    }
    let mut out = [[0u64; 8]; 4];
    let mut any = false;
    // along x: the cells from the first solid one outwards, row by row, in
    // the layers where every row has one
    for (side, low) in [(0, true), (1, false)] {
        let mut beyond = [0u64; 8];
        let mut walled = u64::MAX;
        for z in 0..8 {
            let mut m = solid[z] & if low { LOW * 0x0F } else { LOW * 0xF0 };
            for _ in 0..3 {
                m |= if low { (m >> 1) & (LOW * 0x07) } else { (m << 1) & (LOW * 0xE0) };
            }
            beyond[z] = m & !solid[z];
            walled &= if low { m & LOW } else { m >> 7 & LOW };
        }
        if walled != 0 {
            for z in 0..8 {
                out[side][z] = beyond[z] & (walled * 0xFF);
                any |= out[side][z] != 0;
            }
        }
    }
    for (side, order) in [(2, [3, 2, 1, 0]), (3, [4, 5, 6, 7])] {
        let mut m = 0u64;
        let mut beyond = [0u64; 8];
        for z in order {
            m |= solid[z];
            beyond[z] = m & !solid[z];
        }
        // layers with every lane shut
        let mut walled = m;
        for k in [4, 2, 1] {
            walled &= walled >> k;
        }
        walled &= LOW;
        for z in order {
            // (a corner that two walls cut off goes to the first)
            out[side][z] = beyond[z] & (walled * 0xFF) & !(out[0][z] | out[1][z] | out[2][z]);
            any |= out[side][z] != 0;
        }
    }
    any.then_some(out)
}

/// An upright run of open layers in a column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Span {
    /// Its layers, `lo..hi` (`hi` = [`SKY`] when nothing covers it).
    pub lo: i32,
    pub hi: i32,
    /// Open cells of a layer over its foot: 64, and more beside a thin wall
    /// in the next column.
    pub area: i32,
    /// Where the ground lies on average, cells. It is taken for a slope from
    /// `lo` to as much over `floor`: in a column that only its lower side is
    /// wet of, a little water already stands as high as it would.
    pub floor: f32,
}

impl Span {
    /// Water under `level`, in layers of `area`.
    pub(crate) fn fill(&self, level: f32) -> f32 {
        let (up, half) = ((level - self.lo as f32).max(0.0), self.floor - self.lo as f32);
        if up < 2.0 * half {
            up * up / (4.0 * half)
        } else {
            up - half
        }
    }

    /// The level that this much water stands up to, were it open.
    pub(crate) fn level(&self, fill: f32) -> f32 {
        let half = self.floor - self.lo as f32;
        self.lo as f32 + if fill < half { 2.0 * (half * fill).sqrt() } else { fill + half }
    }
}

/// An opening between two columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Gap {
    /// Its lowest layer, and the one over its highest ([`SKY`]: open up to
    /// where it was looked for).
    pub sill: i32,
    pub top: i32,
    /// Free lanes near the sill, 1..8.
    pub width: f32,
}

impl<'a> Ground<'a> {
    pub(crate) fn new(world: &'a World) -> Self {
        Self { world, chunk: (IVec3::MIN, Land::Unknown), seen: Box::new([const { None }; 64]), before: FastMap::default() }
    }

    /// The land as it was before `cs`.
    pub(crate) fn before(world: &'a World, cs: &ChangeSet) -> Self {
        let mut before: FastMap<IVec3, Was> = FastMap::default();
        for r in &cs.runs {
            for (a, b) in r.segments(BRICK) {
                let at = a.div_euclid(IVec3::splat(BRICK));
                let l = a - at * BRICK;
                let bits = ((1u64 << (b.x - a.x + 1)) - 1) << (l.x + 8 * l.y);
                let was = before.entry(at).or_default();
                let z = l.z as usize;
                was.changed[z] |= bits;
                was.solid[z] |= if blocks_ray(r.old) { bits } else { 0 };
                was.wet[z] |= if r.old == WATER { bits } else { 0 };
            }
        }
        Self { before, ..Self::new(world) }
    }

    /// The water cells of brick `b`.
    pub(crate) fn wet(&self, b: IVec3) -> [u64; 8] {
        let now = self.world.brick(b).map_or([0; 8], |k| k.bits_where(&|m| m == WATER));
        match self.before.get(&b) {
            Some(was) => std::array::from_fn(|z| now[z] & !was.changed[z] | was.wet[z]),
            None => now,
        }
    }

    pub(crate) fn world(&self) -> &'a World {
        self.world
    }

    fn chunk(&mut self, c: IVec3) -> Land<'a> {
        if self.chunk.0 != c {
            let land = match self.world.chunk(c) {
                Some(chunk) => Land::Loaded(chunk),
                None if self.world.open_sky(c * BRICKS_PER_AXIS) => Land::Sky,
                None if self.world.underground(c * BRICKS_PER_AXIS) => Land::Rock,
                None => Land::Unknown,
            };
            self.chunk = (c, land);
        }
        self.chunk.1
    }

    /// The brick, unless nothing is known about it.
    fn see(&mut self, b: IVec3) -> Option<&Seen> {
        static FREE: Seen = Seen { at: IVec3::MIN, closed: [0; 8], cut: None, loaded: true };
        static FULL: Seen = Seen { at: IVec3::MIN, closed: [u64::MAX; 8], cut: None, loaded: true };
        static SKY: Seen = Seen { at: IVec3::MIN, closed: [0; 8], cut: None, loaded: false };
        let slot = ((b.x & 3) | (b.z & 3) << 2 | (b.y & 3) << 4) as usize;
        if self.seen[slot].as_ref().is_some_and(|s| s.at == b) {
            return self.seen[slot].as_ref();
        }
        let was = self.before.get(&b).copied();
        let brick = match self.chunk(b.div_euclid(IVec3::splat(BRICKS_PER_AXIS))) {
            Land::Loaded(chunk) => {
                let l = b.rem_euclid(IVec3::splat(BRICKS_PER_AXIS));
                Some(chunk.brick((l.x + l.y * BRICKS_PER_AXIS + l.z * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize))
            }
            Land::Sky => None,
            Land::Rock => return Some(&FULL),
            Land::Unknown => return None,
        };
        // (only what is worth it is kept)
        let bits = match (brick, was) {
            (None, None) => return Some(&SKY),
            (Some(Brick::Empty), None) => return Some(&FREE),
            (Some(Brick::Uniform(m)), None) => return Some(if blocks_ray(*m) { &FULL } else { &FREE }),
            (Some(brick), None) => brick.bits_where(&blocks_ray),
            (brick, Some(was)) => {
                let bits = brick.map_or([0; 8], |b| b.bits_where(&blocks_ray));
                std::array::from_fn(|z| bits[z] & !was.changed[z] | was.solid[z])
            }
        };
        let cut = cut_off(&bits);
        let mut closed = bits;
        for side in cut.iter().flatten() {
            (0..8).for_each(|z| closed[z] |= side[z]);
        }
        self.seen[slot] = Some(Seen { at: b, closed, cut, loaded: brick.is_some() });
        self.seen[slot].as_ref()
    }

    fn rock(&mut self, b: IVec3) -> Rock {
        match self.see(b) {
            None => Rock::Unknown,
            Some(s) if s.loaded => Rock::Bits(s.closed),
            Some(_) => Rock::Sky,
        }
    }

    /// The open cells of the bricks round `b` that belong to its column: the
    /// side and the cells there.
    pub(crate) fn strips(&mut self, b: IVec3) -> impl Iterator<Item = (IVec3, [u64; 8])> {
        std::array::from_fn::<_, 4, _>(|k| {
            let (x, z) = beside((b.x, b.z), SIDES[k]);
            let next = IVec3::new(x, b.y, z);
            // it is the far side of theirs that faces this one
            self.see(next).and_then(|s| s.cut).map(|c| (next, c[k ^ 1])).filter(|c| c.1 != [0; 8])
        })
        .into_iter()
        .flatten()
    }

    /// The open cells of brick `b`, by the column they belong to.
    pub(crate) fn shares(&mut self, b: IVec3) -> impl Iterator<Item = (Column, [u64; 8])> {
        let own = Some(((b.x, b.z), self.free(b)));
        let cut = self.see(b).and_then(|s| s.cut).unwrap_or_default();
        std::iter::once(own).chain((0..4).map(move |k| Some((beside((b.x, b.z), SIDES[k]), cut[k])).filter(|c| c.1 != [0; 8]))).flatten()
    }

    /// The open cells of brick `b` for its own column.
    pub(crate) fn free(&mut self, b: IVec3) -> [u64; 8] {
        self.see(b).map_or([0; 8], |s| s.closed.map(|w| !w))
    }

    /// Is there land loaded in this column at layer `y`, or sky over it?
    pub(crate) fn known(&mut self, c: Column, y: i32) -> bool {
        !matches!(self.rock(IVec3::new(c.0, y.div_euclid(BRICK), c.1)), Rock::Unknown)
    }

    /// Open cells of layer `y`; None above all loaded land.
    fn open(&mut self, c: Column, y: i32) -> Option<u32> {
        match self.rock(IVec3::new(c.0, y.div_euclid(BRICK), c.1)) {
            Rock::Bits(bits) => {
                let shift = 8 * y.rem_euclid(BRICK);
                let of = |bits: &[u64; 8]| bits.iter().map(|w| (w >> shift & 0xFF).count_ones()).sum::<u32>();
                let own = 64 - of(&bits);
                if own < OPEN {
                    return Some(own);
                }
                Some(own + self.strips(IVec3::new(c.0, y.div_euclid(BRICK), c.1)).map(|s| of(&s.1)).sum::<u32>())
            }
            Rock::Sky => None,
            Rock::Unknown => Some(0),
        }
    }

    /// The span of column `c` that holds layer `y`.
    pub(crate) fn span(&mut self, c: Column, y: i32) -> Option<Span> {
        let mut lo = y;
        match self.open(c, y) {
            Some(n) if n < OPEN => return None,
            _ => {}
        }
        while self.open(c, lo - 1).is_none_or(|n| n >= OPEN) {
            lo -= if lo.rem_euclid(BRICK) == 0 && self.empty(c, lo - 1) { BRICK } else { 1 };
        }
        let mut hi = y + 1;
        loop {
            match self.open(c, hi) {
                None => {
                    hi = SKY;
                    break;
                }
                Some(n) if n < OPEN => break,
                Some(_) if hi.rem_euclid(BRICK) == 0 && self.empty(c, hi) => hi += BRICK,
                Some(_) => hi += 1,
            }
        }
        let (mut area, mut open) = (0, 0);
        let end = hi.min(lo + FOOT);
        for k in lo..end {
            let n = self.open(c, k).unwrap_or(64) as i32;
            area = area.max(n);
            open += n;
        }
        Some(Span { lo, hi, area, floor: end as f32 - open as f32 / area as f32 })
    }

    fn empty(&mut self, c: Column, y: i32) -> bool {
        matches!(self.rock(IVec3::new(c.0, y.div_euclid(BRICK), c.1)), Rock::Bits(b) if b == [0; 8])
    }

    /// How narrow water rising from layer `lo` of the span to layer `hi`
    /// finds it: open cells of the highest layer, or of a narrower one with
    /// more room under it. (Ground that only slopes is no hole.)
    pub(crate) fn throat(&mut self, c: Column, lo: i32, hi: i32) -> i32 {
        let (mut widest, mut throat, mut last) = (0, 64, 64);
        for y in lo..hi {
            last = self.open(c, y).unwrap_or(64) as i32;
            widest = widest.max(last);
            if last < widest {
                throat = throat.min(last);
            }
        }
        throat.min(last)
    }

    /// Room for water to fall through the hole in the ground at layer `y`
    /// of column `c`: its open cells there to a lane of the edge it pours
    /// over. Infinite where there is no hole but open air.
    pub(crate) fn hole(&mut self, c: Column, y: i32) -> f32 {
        const LARGEST: usize = 64;
        let mut at = vec![c];
        let (mut area, mut edge) = (0, 0);
        let mut i = 0;
        while let Some(&c) = at.get(i) {
            i += 1;
            area += self.open(c, y).unwrap_or(0);
            for side in SIDES {
                let far = beside(c, side);
                let mut lanes = self.lanes(if side.1 > 0 { c } else { far }, side.0);
                let (through, over) = (lanes(y), lanes(y + 1));
                if through < LANES {
                    edge += over;
                } else if !at.contains(&far) {
                    if at.len() == LARGEST {
                        return f32::INFINITY;
                    }
                    at.push(far);
                }
            }
        }
        area as f32 / edge.max(1) as f32
    }

    /// Lanes closed in the layers of the brick row `by` between `c` and the
    /// column on its high side along `axis`: a byte a layer.
    fn closed(&mut self, c: Column, axis: usize, by: i32) -> u64 {
        let d = beside(c, (axis, 1));
        let bits = |r: Rock| match r {
            Rock::Bits(b) => b,
            Rock::Sky => [0; 8],
            Rock::Unknown => [u64::MAX; 8],
        };
        let a = bits(self.rock(IVec3::new(c.0, by, c.1)));
        let b = bits(self.rock(IVec3::new(d.0, by, d.1)));
        if axis == 1 {
            return a[4] | a[5] | a[6] | a[7] | b[0] | b[1] | b[2] | b[3];
        }
        let mut out = 0;
        for z in 0..8 {
            let m = (a[z] & 0xF0F0_F0F0_F0F0_F0F0) | (b[z] & 0x0F0F_0F0F_0F0F_0F0F);
            // one bit for each byte that is not zero
            let any = ((((m & 0x7F7F_7F7F_7F7F_7F7F) + 0x7F7F_7F7F_7F7F_7F7F) | m) >> 7) & 0x0101_0101_0101_0101;
            out |= any << z;
        }
        out
    }

    /// Free lanes between `c` and the column on its high side along `axis`,
    /// by layer.
    fn lanes(&mut self, c: Column, axis: usize) -> impl FnMut(i32) -> u32 + use<'_, 'a> {
        let (mut row, mut word) = (i32::MIN, 0);
        move |y| {
            let by = y.div_euclid(BRICK);
            if by != row {
                (row, word) = (by, self.closed(c, axis, by));
            }
            8 - (word >> (8 * y.rem_euclid(BRICK)) & 0xFF).count_ones()
        }
    }

    /// The openings between `c` and the column on its high side along
    /// `axis`, in the layers `lo..hi`, from the bottom up: their lowest layer
    /// and the one over their highest. One that is still open at `reach` has
    /// its top there or higher: it counts as [`SKY`].
    pub(crate) fn gaps(&mut self, c: Column, axis: usize, lo: i32, hi: i32, reach: i32, out: &mut Vec<(i32, i32)>) {
        out.clear();
        let mut lanes = self.lanes(c, axis);
        let mut from = None;
        for y in lo..hi.min(reach) {
            match (lanes(y) >= LANES, from) {
                (true, None) => from = Some(y),
                (false, Some(sill)) => {
                    out.push((sill, y));
                    from = None;
                }
                _ => {}
            }
        }
        out.extend(from.map(|sill| (sill, if reach < hi { SKY } else { hi })));
    }

    /// Free lanes of the opening with this sill: the mean of its lowest layers.
    pub(crate) fn width(&mut self, c: Column, axis: usize, sill: i32) -> f32 {
        let mut lanes = self.lanes(c, axis);
        let (n, sum) = (sill..sill + BRICK).map(&mut lanes).take_while(|&k| k >= LANES).fold((0, 0), |(n, sum), k| (n + 1, sum + k));
        sum as f32 / n.max(1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::STONE;

    #[test]
    fn a_wall_of_one_cell_seals_wherever_it_stands() {
        for at in 0..16 {
            for axis in 0..2 {
                let mut w = World::with_chunks(IVec3::ONE);
                w.fill_box(IVec3::ZERO, IVec3::new(32, 4, 32), STONE);
                let (mut lo, mut hi) = (IVec3::new(0, 4, 0), IVec3::new(32, 20, 32));
                let k = if axis == 0 { 0 } else { 2 };
                (lo[k], hi[k]) = (8 + at, 9 + at);
                w.fill_box(lo, hi, STONE);
                let mut g = Ground::new(&w);
                let mut gaps = vec![];
                let sealed = (0..3).filter(|&i| {
                    let c = if axis == 0 { (i, 1) } else { (1, i) };
                    g.gaps(c, axis, 4, SKY, 30, &mut gaps);
                    assert!(gaps.len() == 1 && gaps[0].1 == SKY);
                    assert_eq!(g.width(c, axis, gaps[0].0), 8.0);
                    gaps[0].0 == 20
                });
                assert_eq!(sealed.count(), 1, "wall at {at} across axis {axis}");
            }
        }
    }

    #[test]
    fn spans_end_at_plates_and_ignore_water() {
        let mut w = World::with_chunks(IVec3::ONE);
        w.fill_box(IVec3::ZERO, IVec3::new(32, 4, 32), STONE);
        w.fill_box(IVec3::new(0, 4, 0), IVec3::new(32, 9, 32), WATER);
        w.fill_box(IVec3::new(0, 17, 0), IVec3::new(32, 18, 32), STONE);
        let mut g = Ground::new(&w);
        assert_eq!(g.span((1, 1), 6), Some(Span { lo: 4, hi: 17, area: 64, floor: 4.0 }));
        assert_eq!(g.span((1, 1), 17), None);
        assert_eq!(g.span((1, 1), 25), Some(Span { lo: 18, hi: SKY, area: 64, floor: 18.0 }));
        // half of the ground a step higher: its share of the water is missing
        w.fill_box(IVec3::new(8, 18, 8), IVec3::new(12, 20, 16), STONE);
        assert_eq!(Ground::new(&w).span((1, 1), 25).unwrap().floor, 19.0);
    }
}
