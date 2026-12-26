//! What the land leaves open for water: the upright spans of a 10 cm
//! column, and the openings between two columns side by side.
//!
//! An opening is read along the eight lanes that join the middles of the
//! two columns. A wall one cell thick crosses the lanes of exactly one pair
//! of columns wherever in them it stands, so it always holds water back.
//! The cells of a column behind such a wall belong to the column next door.

use super::PART;
use crate::crew::survey;
use crate::fasthash::{FastMap, FastSet};
use crate::material::blocks_ray;
use crate::material::ids::WATER;
use crate::world::{Brick, ChangeSet, Chunk, World, BRICK, BRICKS_PER_AXIS};
use glam::IVec3;

/// The top of a span under the open sky.
pub(crate) const SKY: i32 = i32::MAX / 4;
/// Open cells (of 64) a layer needs to let water stand in it.
pub(crate) const OPEN: u32 = 12;
/// Free lanes (of 8) an opening needs.
const LANES: u32 = 2;
/// The most columns a hole takes up.
pub(crate) const LARGEST: usize = 64;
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

/// What there is of a brick for its column.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// No solid cell.
    Free,
    /// Nothing else.
    Full,
    Bits,
    /// Nothing is loaded there, and there is land under it.
    Sky,
    /// Not loaded.
    Unknown,
}

/// A brick as water finds it.
#[derive(Clone, Copy)]
struct Seen {
    at: IVec3,
    kind: Kind,
    /// Some of its open cells are cut off from its middle ([`Ground::cuts`]).
    cut: bool,
    /// Its layers with room for water to stand in, a bit each.
    open: u8,
    /// Open cells of each layer.
    room: [u8; 8],
    /// Cells closed to its column: the solid ones and the ones cut off.
    closed: [u64; 8],
}

impl Seen {
    const NONE: Self = Self { at: IVec3::MIN, ..Self::plain(Kind::Unknown) };
    const FREE: Self = Self::plain(Kind::Free);
    const FULL: Self = Self::plain(Kind::Full);
    const SKY: Self = Self::plain(Kind::Sky);
    const UNKNOWN: Self = Self::plain(Kind::Unknown);

    const fn plain(kind: Kind) -> Self {
        let free = matches!(kind, Kind::Free | Kind::Sky);
        Self {
            at: IVec3::ZERO,
            kind,
            cut: false,
            open: if free { u8::MAX } else { 0 },
            room: [if free { 64 } else { 0 }; 8],
            closed: [if free { 0 } else { u64::MAX }; 8],
        }
    }

    fn of(at: IVec3, closed: [u64; 8], cut: bool) -> Self {
        // the solid cells of each layer, a byte a layer
        let mut sums = 0u64;
        for w in closed {
            let w = w - ((w >> 1) & 0x5555_5555_5555_5555);
            let w = (w & 0x3333_3333_3333_3333) + ((w >> 2) & 0x3333_3333_3333_3333);
            sums += (w + (w >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        }
        let room = sums.to_le_bytes().map(|n| 64 - n);
        let open = room.iter().enumerate().fold(0, |m, (y, &n)| m | u8::from(u32::from(n) >= OPEN) << y);
        Self { at, kind: Kind::Bits, cut, open, room, closed }
    }
}

/// The open cells of a brick that are cut off from its middle by a wall
/// right across it, by the side they lie on (see [`SIDES`]).
type Cut = [[u64; 8]; 4];

/// Bricks and chunks that are kept, by the low bits of where they are.
const BRICKS: usize = 256;
const CHUNKS: usize = 512;

/// Reads the land of columns, keeping what it read last.
pub(crate) struct Ground<'a> {
    world: &'a World,
    chunks: Box<[Kept<'a>]>,
    seen: Box<[Seen]>,
    /// The cells cut off in `seen`, slot by slot.
    cuts: Box<[Cut]>,
    /// What was there before a change.
    before: Option<&'a Before>,
    /// Spans that were read ahead ([`Ground::learn`]), with the natural water
    /// in them.
    learnt: FastMap<Column, Vec<(Span, Natural)>>,
    /// Chunk columns and the brick rows that are loaded there.
    rows: FastMap<Column, Option<(i32, i32)>>,
}

/// A chunk that was looked at.
#[derive(Clone, Copy)]
struct Kept<'a> {
    at: IVec3,
    land: Land<'a>,
    /// There may be water in it. None: not looked.
    wet: Option<bool>,
}

/// What there is of the land in a chunk.
#[derive(Clone, Copy)]
enum Land<'a> {
    Loaded(&'a Chunk),
    /// Loaded, nothing but air or water in it, or nothing but rock.
    Open(&'a Chunk),
    Shut(&'a Chunk),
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

/// The layer over the natural water of a span, and how much it is.
type Natural = Option<(i32, i32)>;

/// The land as it was before a change, where that changed it.
#[derive(Default)]
pub(crate) struct Before {
    bricks: FastMap<IVec3, Was>,
    /// Chunks that held water then.
    wet: FastSet<IVec3>,
}

impl Before {
    /// (`changes`: one after another.)
    pub(crate) fn new(changes: &[ChangeSet]) -> Self {
        let mut before = Self::default();
        for r in changes.iter().flat_map(|cs| cs.runs.iter()) {
            for (a, b) in r.segments(BRICK) {
                let at = a.div_euclid(IVec3::splat(BRICK));
                let l = a - at * BRICK;
                let bits = ((1u64 << (b.x - a.x + 1)) - 1) << (l.x + 8 * l.y);
                let was = before.bricks.entry(at).or_default();
                let z = l.z as usize;
                // (what the first of them found there)
                let bits = bits & !was.changed[z];
                was.changed[z] |= bits;
                was.solid[z] |= if blocks_ray(r.old) { bits } else { 0 };
                if r.old == WATER && bits != 0 {
                    was.wet[z] |= bits;
                    before.wet.insert(at.div_euclid(IVec3::splat(BRICKS_PER_AXIS)));
                }
            }
        }
        before
    }
}

/// First cells along x of the rows of a brick word.
const LOW: u64 = 0x0101_0101_0101_0101;

/// The layers of a brick that hold any of these cells, a bit each.
fn layers_with(bits: &[u64; 8]) -> u8 {
    let any = bits.iter().fold(0, |a, b| a | b).to_le_bytes();
    any.iter().enumerate().fold(0, |m, (y, &row)| m | u8::from(row != 0) << y)
}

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
fn cut_off(solid: &[u64; 8]) -> Option<Cut> {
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

/// A hole in the ground, all round it: no more than [`LARGEST`] columns.
#[derive(Clone, Debug)]
pub(crate) struct Hole {
    /// The columns it takes up, and its open cells in each.
    pub at: Vec<(Column, u32)>,
    /// Lanes that lead to it over its rim.
    pub rim: u32,
}

impl Hole {
    pub(crate) fn cells(&self) -> u32 {
        self.at.iter().map(|h| h.1).sum()
    }

    /// Room for water to fall through it: its open cells to a lane of its
    /// rim.
    pub(crate) fn room(&self) -> f32 {
        self.cells() as f32 / self.rim.max(1) as f32
    }
}

impl<'a> Ground<'a> {
    pub(crate) fn new(world: &'a World) -> Self {
        Self {
            world,
            chunks: vec![Kept { at: IVec3::MIN, land: Land::Unknown, wet: None }; CHUNKS].into(),
            seen: vec![Seen::NONE; BRICKS].into(),
            cuts: Box::new([]),
            before: None,
            learnt: FastMap::default(),
            rows: FastMap::default(),
        }
    }

    /// The land as it was before a change.
    pub(crate) fn before(world: &'a World, before: &'a Before) -> Self {
        Self { before: Some(before), ..Self::new(world) }
    }

    fn was(&self, b: IVec3) -> Option<&'a Was> {
        self.before.and_then(|w| w.bricks.get(&b))
    }

    /// The brick `b` itself, if it is loaded.
    pub(crate) fn brick(&mut self, b: IVec3) -> Option<&'a Brick> {
        match self.chunk(b.div_euclid(IVec3::splat(BRICKS_PER_AXIS))) {
            Land::Loaded(chunk) => {
                let l = b.rem_euclid(IVec3::splat(BRICKS_PER_AXIS));
                Some(chunk.brick((l.x + l.y * BRICKS_PER_AXIS + l.z * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize))
            }
            Land::Open(chunk) | Land::Shut(chunk) => Some(chunk.brick(0)),
            Land::Sky | Land::Rock | Land::Unknown => None,
        }
    }

    /// The water cells of brick `b`.
    pub(crate) fn wet(&mut self, b: IVec3) -> [u64; 8] {
        let now = self.brick(b).filter(|k| super::water_brick(k)).map_or([0; 8], |k| k.bits_where(&|m| m == WATER));
        match self.was(b) {
            Some(was) => std::array::from_fn(|z| now[z] & !was.changed[z] | was.wet[z]),
            None => now,
        }
    }

    /// May there be water in brick row `by` of column `c`? Asked of the
    /// chunk, and of the ones beside it whose cells may be the column's.
    pub(crate) fn may_be_wet(&mut self, c: Column, by: i32) -> bool {
        let n = BRICKS_PER_AXIS;
        let at = IVec3::new(c.0.div_euclid(n), by.div_euclid(n), c.1.div_euclid(n));
        let (x, z) = (c.0.rem_euclid(n), c.1.rem_euclid(n));
        let beside = [(x == 0, IVec3::NEG_X), (x == n - 1, IVec3::X), (z == 0, IVec3::NEG_Z), (z == n - 1, IVec3::Z)];
        self.chunk_wet(at) || beside.into_iter().any(|(edge, d)| edge && self.chunk_wet(at + d))
    }

    fn chunk_wet(&mut self, c: IVec3) -> bool {
        let now = match self.chunk(c) {
            Land::Loaded(chunk) => match self.chunks[Self::place(c)].wet {
                Some(wet) => wet,
                None => *self.chunks[Self::place(c)].wet.insert(chunk.kinds().any(super::water_brick)),
            },
            Land::Open(chunk) => super::water_brick(chunk.brick(0)),
            Land::Shut(_) | Land::Sky | Land::Rock | Land::Unknown => false,
        };
        now || self.before.is_some_and(|w| w.wet.contains(&c))
    }

    /// The brick rows loaded in a column: from, to.
    pub(crate) fn rows(&mut self, c: Column) -> Option<(i32, i32)> {
        let n = BRICKS_PER_AXIS;
        let (x, z) = (c.0.div_euclid(n), c.1.div_euclid(n));
        let world = self.world;
        *self.rows.entry((x, z)).or_insert_with(|| {
            let mut loaded = (-64..=64).filter(|&y| world.chunk(IVec3::new(x, y, z)).is_some());
            let lo = loaded.next()?;
            Some((lo * n, (loaded.next_back().unwrap_or(lo) + 1) * n))
        })
    }

    pub(crate) fn world(&self) -> &'a World {
        self.world
    }

    fn place(c: IVec3) -> usize {
        ((c.x & 3) | (c.z & 3) << 2 | (c.y & 31) << 4) as usize
    }

    fn chunk(&mut self, c: IVec3) -> Land<'a> {
        let kept = &mut self.chunks[Self::place(c)];
        if kept.at != c {
            let land = match self.world.chunk(c) {
                Some(chunk) => match chunk.brick(0) {
                    Brick::Empty if chunk.is_collapsed() => Land::Open(chunk),
                    Brick::Uniform(m) if chunk.is_collapsed() => {
                        if blocks_ray(*m) {
                            Land::Shut(chunk)
                        } else {
                            Land::Open(chunk)
                        }
                    }
                    _ => Land::Loaded(chunk),
                },
                None if self.world.open_sky(c * BRICKS_PER_AXIS) => Land::Sky,
                None if self.world.underground(c * BRICKS_PER_AXIS) => Land::Rock,
                None => Land::Unknown,
            };
            *kept = Kept { at: c, land, wet: None };
        }
        kept.land
    }

    fn slot(b: IVec3) -> usize {
        ((b.x & 7) | (b.z & 7) << 3 | (b.y & 3) << 6) as usize
    }

    /// The brick as its column finds it.
    fn see(&mut self, b: IVec3) -> &Seen {
        let slot = Self::slot(b);
        if self.seen[slot].at == b {
            return &self.seen[slot];
        }
        let was = self.was(b);
        let Some(brick) = self.brick(b) else {
            return match self.chunk(b.div_euclid(IVec3::splat(BRICKS_PER_AXIS))) {
                Land::Sky => &Seen::SKY,
                Land::Rock => &Seen::FULL,
                _ => &Seen::UNKNOWN,
            };
        };
        let bits = match (brick, was) {
            (Brick::Empty, None) => return &Seen::FREE,
            (Brick::Uniform(m), None) => return if blocks_ray(*m) { &Seen::FULL } else { &Seen::FREE },
            (brick, None) => brick.bits_where(&blocks_ray),
            (brick, Some(was)) => {
                let bits = brick.bits_where(&blocks_ray);
                std::array::from_fn(|z| bits[z] & !was.changed[z] | was.solid[z])
            }
        };
        let mut closed = bits;
        let cut = cut_off(&bits);
        if let Some(cut) = &cut {
            if self.cuts.is_empty() {
                self.cuts = vec![[[0; 8]; 4]; BRICKS].into();
            }
            self.cuts[slot] = *cut;
            for side in cut {
                (0..8).for_each(|z| closed[z] |= side[z]);
            }
        }
        self.seen[slot] = Seen::of(b, closed, cut.is_some());
        &self.seen[slot]
    }

    /// The cells of brick `b` cut off on its side `k`.
    fn cut(&mut self, b: IVec3, k: usize) -> Option<[u64; 8]> {
        (self.see(b).cut).then(|| self.cuts[Self::slot(b)][k]).filter(|c| *c != [0; 8])
    }

    /// The open cells of the bricks round `b` that belong to its column: the
    /// side and the cells there.
    pub(crate) fn strips(&mut self, b: IVec3) -> impl Iterator<Item = (IVec3, [u64; 8])> + use<> {
        std::array::from_fn::<_, 4, _>(|k| {
            let (x, z) = beside((b.x, b.z), SIDES[k]);
            let next = IVec3::new(x, b.y, z);
            // it is the far side of theirs that faces this one
            self.cut(next, k ^ 1).map(|c| (next, c))
        })
        .into_iter()
        .flatten()
    }

    /// The open cells of brick `b`, by the column they belong to.
    pub(crate) fn shares(&mut self, b: IVec3) -> impl Iterator<Item = (Column, [u64; 8])> + use<> {
        let own = Some(((b.x, b.z), self.free(b)));
        let cut: [_; 4] = std::array::from_fn(|k| self.cut(b, k).map(|c| (beside((b.x, b.z), SIDES[k]), c)));
        std::iter::once(own).chain(cut).flatten()
    }

    /// The open cells of brick `b` for its own column.
    pub(crate) fn free(&mut self, b: IVec3) -> [u64; 8] {
        self.see(b).closed.map(|w| !w)
    }

    /// Is there land loaded in this column at layer `y`, or sky over it?
    pub(crate) fn known(&mut self, c: Column, y: i32) -> bool {
        self.see(IVec3::new(c.0, y.div_euclid(BRICK), c.1)).kind != Kind::Unknown
    }

    /// Open cells of layer `y`; None above all loaded land.
    fn open(&mut self, c: Column, y: i32) -> Option<u32> {
        let b = IVec3::new(c.0, y.div_euclid(BRICK), c.1);
        let s = self.see(b);
        if s.kind == Kind::Sky {
            return None;
        }
        let row = y.rem_euclid(BRICK);
        let own = u32::from(s.room[row as usize]);
        if own < OPEN {
            return Some(own);
        }
        let of = |bits: &[u64; 8]| bits.iter().map(|w| (w >> (8 * row) & 0xFF).count_ones()).sum::<u32>();
        Some(own + self.strips(b).map(|s| of(&s.1)).sum::<u32>())
    }

    /// The bricks from row `by` on, up or down, that are like it: the rest
    /// of a chunk that is all air.
    fn run(&mut self, c: Column, by: i32, up: bool) -> i32 {
        let n = BRICKS_PER_AXIS;
        let l = by.rem_euclid(n);
        match self.chunk(IVec3::new(c.0.div_euclid(n), by.div_euclid(n), c.1.div_euclid(n))) {
            Land::Open(_) if self.before.is_none() => {
                if up {
                    n - l
                } else {
                    l + 1
                }
            }
            _ => 1,
        }
    }

    /// Read ahead, on all cores: the first span at or over each of these
    /// layers ([`Net::fill`] looks no further than `up` for one).
    ///
    /// [`Net::fill`]: super::net::Net::fill
    pub(crate) fn learn(&mut self, at: &[(Column, i32)], up: i32) {
        let world = self.world;
        let read = |ground: &mut Ground, &(c, y): &(Column, i32)| {
            let span = (y..y + up).find_map(|k| ground.span(c, k))?;
            Some((c, (span, ground.natural_water(c, span))))
        };
        for (c, span) in survey(|| Ground::new(world), at, read).into_iter().flatten() {
            self.learnt.entry(c).or_default().push(span);
        }
    }

    /// The layer over the natural water in a span of column `c`, and how much
    /// it is.
    pub(crate) fn natural_water(&mut self, c: Column, span: Span) -> Natural {
        if let Some((_, water)) = self.learnt.get(&c).and_then(|all| all.iter().find(|s| s.0 == span)) {
            return *water;
        }
        let mut found = None;
        let mut units = 0;
        let mut by = span.lo.div_euclid(BRICK);
        while by * BRICK < span.hi {
            let at = IVec3::new(c.0, by, c.1);
            if self.brick(at).is_none() {
                return found;
            }
            let cells = self.wet_cells(at);
            for y in (by * BRICK).max(span.lo)..(by * BRICK + BRICK).min(span.hi) {
                let cells = cells[(y - by * BRICK) as usize];
                if cells > 0 {
                    units += cells * PART;
                    found = Some((y + 1, units));
                } else if found.is_some() || y > span.lo + BRICK {
                    return found;
                }
            }
            by += 1;
        }
        found
    }

    /// Cells of water of brick `b`'s column in each layer of it.
    fn wet_cells(&mut self, b: IVec3) -> [i32; 8] {
        let mut out = [0; 8];
        let mut add = |wet: [u64; 8], free: [u64; 8]| {
            for (w, f) in wet.into_iter().zip(free).filter(|(w, _)| *w != 0) {
                out.iter_mut().zip((w & f).to_le_bytes()).for_each(|(n, row)| *n += row.count_ones() as i32);
            }
        };
        add(self.wet(b), self.free(b));
        for (b, free) in self.strips(b) {
            add(self.wet(b), free);
        }
        out
    }

    /// The layers of column `c` with water in them, from the bottom up, and
    /// how much.
    pub(crate) fn wet_layers(&mut self, c: Column) -> Vec<(i32, i64)> {
        let mut out = vec![];
        let Some((mut by, top)) = self.rows(c) else { return out };
        while by < top {
            if !self.may_be_wet(c, by) {
                by += BRICKS_PER_AXIS - by.rem_euclid(BRICKS_PER_AXIS);
                continue;
            }
            let cells = self.wet_cells(IVec3::new(c.0, by, c.1));
            out.extend((by * BRICK..).zip(cells).filter(|(_, n)| *n > 0).map(|(y, n)| (y, i64::from(n) * i64::from(PART))));
            by += 1;
        }
        out
    }

    /// The bricks of column `c` that show water, and the layers they do in,
    /// a bit each.
    pub(crate) fn wet_bricks(&mut self, c: Column) -> Vec<(IVec3, u8)> {
        let mut out = vec![];
        let Some((mut by, top)) = self.rows(c) else { return out };
        while by < top {
            if !self.may_be_wet(c, by) {
                by += BRICKS_PER_AXIS - by.rem_euclid(BRICKS_PER_AXIS);
                continue;
            }
            let b = IVec3::new(c.0, by, c.1);
            if self.brick(b).is_some_and(super::water_brick) {
                out.push((b, layers_with(&self.wet(b))));
            }
            by += 1;
        }
        out
    }

    /// The lowest layer from `lo` to `hi` in which column `c` shows water.
    pub(crate) fn first_water(&mut self, c: Column, lo: i32, hi: i32) -> Option<i32> {
        (lo.div_euclid(BRICK)..=hi.div_euclid(BRICK)).find_map(|by| {
            let b = IVec3::new(c.0, by, c.1);
            self.brick(b).filter(|k| super::water_brick(k))?;
            let wet = layers_with(&self.wet(b));
            (lo.max(by * BRICK)..=hi.min(by * BRICK + BRICK - 1)).find(|y| wet >> (y - by * BRICK) & 1 != 0)
        })
    }

    /// The span of column `c` that holds layer `y`.
    pub(crate) fn span(&mut self, c: Column, y: i32) -> Option<Span> {
        if let Some((span, _)) = self.learnt.get(&c).and_then(|all| all.iter().find(|s| s.0.lo <= y && y < s.0.hi)) {
            return Some(*span);
        }
        let brick = |y: i32| IVec3::new(c.0, y.div_euclid(BRICK), c.1);
        let here = self.see(brick(y));
        if here.open >> y.rem_euclid(BRICK) & 1 == 0 {
            return None;
        }
        // down to the first layer that is not open, then up
        let mut lo = y;
        loop {
            let b = brick(lo - 1);
            let s = self.see(b);
            let shut = !s.open & (u8::MAX >> (BRICK - 1 - (lo - 1).rem_euclid(BRICK)));
            if shut != 0 {
                lo = b.y * BRICK + BRICK - shut.leading_zeros() as i32;
                break;
            }
            let run = if s.kind == Kind::Free { self.run(c, b.y, false) } else { 1 };
            lo = (b.y + 1 - run) * BRICK;
        }
        let mut hi = y + 1;
        loop {
            let b = brick(hi);
            let s = self.see(b);
            if s.kind == Kind::Sky {
                hi = SKY;
                break;
            }
            let shut = !s.open & (u8::MAX << hi.rem_euclid(BRICK));
            if shut != 0 {
                hi = b.y * BRICK + shut.trailing_zeros() as i32;
                break;
            }
            let run = if s.kind == Kind::Free { self.run(c, b.y, true) } else { 1 };
            hi = (b.y + run) * BRICK;
        }
        Some(self.measured(c, lo, hi))
    }

    /// The layers `lo..hi` of column `c`, all open, as a span.
    pub(crate) fn measured(&mut self, c: Column, lo: i32, hi: i32) -> Span {
        let (mut area, mut open) = (0, 0);
        let end = hi.min(lo + FOOT);
        for k in lo..end {
            let n = self.open(c, k).unwrap_or(64) as i32;
            area = area.max(n);
            open += n;
        }
        Span { lo, hi, area, floor: end as f32 - open as f32 / area as f32 }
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

    /// The hole in the ground at layer `y` of column `c`. If there is none
    /// but open air, that goes on for more than [`LARGEST`] columns: the ones
    /// that were looked at.
    pub(crate) fn hole(&mut self, c: Column, y: i32) -> Result<Hole, Vec<Column>> {
        let mut at = vec![c];
        let (mut cells, mut rim) = (vec![], 0);
        while let Some(&c) = at.get(cells.len()) {
            cells.push(self.open(c, y).unwrap_or(0));
            for side in SIDES {
                let far = beside(c, side);
                let mut lanes = self.lanes(if side.1 > 0 { c } else { far }, side.0);
                let (through, over) = (lanes(y), lanes(y + 1));
                if through < LANES {
                    rim += over;
                } else if !at.contains(&far) {
                    if at.len() == LARGEST {
                        return Err(at);
                    }
                    at.push(far);
                }
            }
        }
        Ok(Hole { at: at.into_iter().zip(cells).collect(), rim })
    }

    /// The hole that has opened under water that stood on layer `y` of column
    /// `c`, and the layer over it. What went from there may have stuck out of
    /// the ground round it, or lain deeper than that, by a brick at most.
    /// (`wide`: columns and layers known to be in the open.)
    pub(crate) fn opened(&mut self, c: Column, y: i32, wide: &mut FastSet<(Column, i32)>) -> Option<(i32, Hole)> {
        let mut up = false;
        for k in 0..=BRICK {
            let sill = if up { y + k } else { y - k };
            if !up && self.open(c, sill - 1).is_some_and(|n| n < OPEN) {
                return None;
            }
            let hole = if wide.contains(&(c, sill)) { Err(vec![]) } else { self.hole(c, sill - 1) };
            match hole {
                Ok(hole) if hole.rim > 0 => return Some((sill, hole)),
                // (in a shaft: the ground round it is higher)
                Ok(_) if k == 0 => up = true,
                Ok(_) if up => {}
                Ok(_) => return None,
                Err(open) => {
                    wide.extend(open.into_iter().map(|c| (c, sill)));
                    if up {
                        return None;
                    }
                }
            }
        }
        None
    }

    /// Lanes closed in the layers of the brick row `by` between `c` and the
    /// column on its high side along `axis`: a byte a layer.
    fn closed(&mut self, c: Column, axis: usize, by: i32) -> u64 {
        let d = beside(c, (axis, 1));
        let a = self.see(IVec3::new(c.0, by, c.1)).closed;
        let b = self.see(IVec3::new(d.0, by, d.1)).closed;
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
