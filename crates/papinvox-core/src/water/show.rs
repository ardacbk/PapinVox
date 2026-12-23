//! What a water cell shows, worked out from the water as it stands
//! without changing anything: many cells are looked at for every one
//! whose display does change, so this part of a step is read-only and
//! can be done for many cells at a time.

use super::{Geo, WChunk, Water, FULL, LEVEL, MIN_SPREAD, SIDE, UNIT, UNKNOWN};
use crate::fasthash::FastMap;
use glam::IVec3;
use std::cell::Cell;

/// The volume of one row of solid cells over a whole water cell.
const ROW: u16 = FULL / SIDE as u16;

/// A value, or the cell whose geometry has to be worked out first.
pub(super) type Known<T> = Result<T, IVec3>;

/// What has been found out about the columns in one pass.
#[derive(Default)]
pub(super) struct Levels {
    shown: FastMap<IVec3, Option<i32>>,
    /// By column (x, z): the runs of wet cells with open faces between
    /// them that were walked, as their lowest and highest cell.
    runs: FastMap<(i32, i32), Vec<(i32, i32)>>,
}

/// The level that drives the water of a cell and the height of the cell
/// whose surface it is, found once in a pass.
pub(super) type Heads = FastMap<IVec3, (i32, i32)>;

/// What a pass has to know of a face between two cells `a` and `b`
/// before it moves water through it.
#[derive(Clone, Copy)]
pub(super) struct Side {
    /// Open area of the face (1..=4).
    pub(super) k: i32,
    pub(super) va: u16,
    pub(super) vb: u16,
    /// Less than this does not spread out of `a` and `b`.
    pub(super) ta: u16,
    pub(super) tb: u16,
    /// [`Reader::head`] of `a` and of `b`.
    pub(super) heads: [(i32, i32); 2],
}

/// What a cell is to show.
#[derive(Clone, Copy)]
pub(super) enum Shown {
    /// On its way down: drawn as a falling section.
    Falling,
    /// At rest or spreading (see [`Still`]).
    Still(Still),
}

/// How water at rest stands in a cell, in one number: that number is kept
/// to tell whether the cell has to be drawn anew, so nothing that is drawn
/// may depend on anything it does not hold.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Still(pub(super) u32);

impl Still {
    const SLOPE: u32 = 1 << 28;
    /// Corner levels are seven bits each, from so many rows under the cell.
    const UNDER: i32 = 40;

    /// So many rows of cells in the lower and in the upper half.
    fn flat((lower, upper): (i32, i32)) -> Self {
        Self(lower as u32 | (upper as u32) << 8)
    }

    /// A slope through the level at the four corners, in rows over the
    /// bottom of the cell.
    fn slope(corners: [i32; 4]) -> Self {
        Self(corners.iter().fold(Self::SLOPE >> 28, |code, &rows| code << 7 | (rows + Self::UNDER).clamp(0, 127) as u32))
    }

    /// How many rows of the upper or the lower half are water, by the
    /// column (x, z) of the cell.
    pub(super) fn rows(self) -> impl Fn(bool, i32, i32) -> i32 {
        const N: i32 = SIDE;
        const HALF: i32 = SIDE / 2;
        let mut tall = [0; (N * N) as usize];
        let sloped = self.0 & Self::SLOPE != 0;
        if sloped {
            let c = [21, 14, 7, 0].map(|bits| (self.0 >> bits & 127) as i32 - Self::UNDER);
            for (z, x) in (0..N).flat_map(|z| (0..N).map(move |x| (z, x))) {
                let (u, v) = (2 * x + 1, 2 * z + 1);
                let h = c[0] * (2 * N - u) * (2 * N - v) + c[1] * u * (2 * N - v) + c[2] * (2 * N - u) * v + c[3] * u * v;
                tall[(z * N + x) as usize] = (h + 2 * N * N).div_euclid(4 * N * N);
            }
        }
        move |upper, x, z| {
            if sloped {
                (tall[(z * N + x) as usize] - if upper { HALF } else { 0 }).clamp(0, HALF)
            } else {
                (self.0 >> if upper { 8 } else { 0 } & 0xff) as i32
            }
        }
    }
}

/// A chunk asked for and what was there.
type Seen<'a> = (IVec3, Option<&'a WChunk>);

pub(super) struct Reader<'a> {
    water: &'a Water,
    /// The chunks asked for last (see `chunks`): `None` for one not there.
    recent: [Cell<Option<Seen<'a>>>; 4],
}

impl<'a> Reader<'a> {
    pub(super) fn new(water: &'a Water) -> Self {
        Self { water, recent: Default::default() }
    }

    #[inline]
    fn chunk(&self, w: IVec3) -> (Option<&'a WChunk>, usize) {
        let (c, i) = Water::chunk_of(w);
        let recent = &self.recent[(c.x + 2 * c.y + 3 * c.z) as usize & 3];
        if let Some((at, chunk)) = recent.get() {
            if at == c {
                return (chunk, i);
            }
        }
        let chunk = self.water.chunks.find(&c);
        recent.set(Some((c, chunk)));
        (chunk, i)
    }

    #[inline]
    fn vol(&self, w: IVec3) -> u16 {
        let (chunk, i) = self.chunk(w);
        chunk.map_or(0, |ch| ch.vol[i])
    }

    #[inline]
    fn geo(&self, w: IVec3) -> Known<Geo> {
        match self.chunk(w) {
            (Some(ch), i) if ch.geo[i] != UNKNOWN => Ok(Geo::unpack(ch.geo[i])),
            _ => Err(w),
        }
    }

    fn cap(&self, w: IVec3) -> Known<u16> {
        Ok(self.geo(w)?.cap())
    }

    /// As [`Water::face`].
    fn face(&self, w: IVec3, d: IVec3) -> Known<u16> {
        let axis = if d.x != 0 {
            0
        } else if d.y != 0 {
            1
        } else {
            2
        };
        let (a, b) = if d[axis] > 0 { (w, w + d) } else { (w + d, w) };
        let ga = self.geo(a)?;
        let open = ga.face[axis];
        if open > 0 {
            let gb = self.geo(b)?;
            let face = b[axis] * SIDE;
            let passages = &self.water.passages;
            if (ga.partial && passages.get(&a).is_some_and(|c| c.hi[axis] < face)) || (gb.partial && passages.get(&b).is_some_and(|c| c.lo[axis] > face)) {
                return Ok(0);
            }
        }
        Ok(open)
    }

    /// As [`Water::level`].
    fn surface(&self, w: IVec3, v: u16) -> Known<i32> {
        let g = self.geo(w)?;
        let (lo, hi) = (g.lo as i32 * UNIT as i32, g.hi as i32 * UNIT as i32);
        let v = v as i32;
        let half = LEVEL / 2;
        let local = if lo > 0 && v <= lo {
            v * half / lo
        } else if hi > 0 {
            half + (v - lo).max(0) * half / hi
        } else {
            LEVEL
        };
        Ok(w.y * LEVEL + local)
    }

    /// Level that drives sideways flow out of `w`: its own surface, or for
    /// a full cell under more water, the surface of the column above it
    /// (hydrostatic pressure), and the height of the cell whose surface
    /// that is.
    fn head(&self, w: IVec3, memo: &mut Heads) -> Known<(i32, i32)> {
        if let Some(&head) = memo.get(&w) {
            return Ok(head);
        }
        let v = self.vol(w);
        let up = w + IVec3::Y;
        let head = if v > 0 && v >= self.cap(w)? && self.vol(up) > 0 && !self.water.down.contains_key(&up) && self.face(w, IVec3::Y)? > 0 {
            self.head(up, memo)?
        } else {
            (self.surface(w, v)?, w.y)
        };
        memo.insert(w, head);
        Ok(head)
    }

    /// Less than this in `w` does not spread sideways. Water lying on a
    /// floor spreads no thinner than the one row of cells that shows it: a
    /// puddle stays where it can be seen.
    fn thin(&self, w: IVec3) -> Known<u16> {
        Ok(if self.cap(w - IVec3::Y)? == 0 { ROW } else { MIN_SPREAD })
    }

    /// The face of `a` towards `d`, or `None` for one that is closed or
    /// has nothing to move on either side.
    pub(super) fn side(&self, a: IVec3, d: IVec3, memo: &mut Heads) -> Known<Option<Side>> {
        let b = a + d;
        let k = self.face(a, d)? as i32;
        let (va, vb) = (self.vol(a), self.vol(b));
        // (the floor under a cell is looked at only for water this thin)
        let thinnest = MIN_SPREAD.max(ROW);
        let (ta, tb) = (if va < thinnest { self.thin(a)? } else { 0 }, if vb < thinnest { self.thin(b)? } else { 0 });
        if k == 0 || (va < ta && vb < tb) {
            return Ok(None);
        }
        Ok(Some(Side { k, va, vb, ta, tb, heads: [self.head(a, memo)?, self.head(b, memo)?] }))
    }

    /// The level shown for the column of `c`, in sixteenths of a row of
    /// cells: the top of the water at `c` or just under it.
    fn level(&self, c: IVec3, memo: &mut Levels) -> Known<Option<i32>> {
        if let Some(&l) = memo.shown.get(&c) {
            return Ok(l);
        }
        let l = self.find_level(c, memo)?;
        memo.shown.insert(c, l);
        Ok(l)
    }

    /// The lowest and highest cell of the run of wet cells that wet cell
    /// `c` lies in: one over the other with an open face between them.
    fn run(&self, c: IVec3, memo: &mut Levels) -> Known<(i32, i32)> {
        if let Some(&run) = memo.runs.get(&(c.x, c.z)).and_then(|runs| runs.iter().find(|run| run.0 <= c.y && c.y <= run.1)) {
            return Ok(run);
        }
        let (mut lo, mut hi) = (c, c);
        while self.vol(hi + IVec3::Y) > 0 && self.face(hi, IVec3::Y)? > 0 {
            hi += IVec3::Y;
        }
        while self.vol(lo - IVec3::Y) > 0 && self.face(lo, IVec3::NEG_Y)? > 0 {
            lo -= IVec3::Y;
        }
        memo.runs.entry((c.x, c.z)).or_default().push((lo.y, hi.y));
        Ok((lo.y, hi.y))
    }

    fn find_level(&self, c: IVec3, memo: &mut Levels) -> Known<Option<i32>> {
        let mut top = c;
        if self.vol(top) == 0 {
            loop {
                if top.y < c.y - 1 || self.face(top, IVec3::NEG_Y)? == 0 {
                    return Ok(None);
                }
                top -= IVec3::Y;
                if self.vol(top) > 0 {
                    break;
                }
            }
        }
        // (four cells up at most, and six down from there)
        let run = self.run(top, memo)?;
        top.y = run.1.min(c.y + 4).max(top.y);
        // what has nothing under it is on its way down: drops, no surface
        let foot = top.with_y(run.0.max(top.y - 6));
        let under = foot - IVec3::Y;
        if self.face(foot, IVec3::NEG_Y)? > 0 && self.vol(under) == 0 && self.cap(under)? > 0 {
            return Ok(None);
        }
        let cap = i32::from(self.cap(top)?);
        let n = SIDE;
        Ok((cap > 0).then(|| (top.y * n * 16) + i32::from(self.vol(top)).min(cap) * n * 16 / cap))
    }

    /// The shown level at the four corners of `w` (-x-z, +x-z, -x+z,
    /// +x+z): the mean over the wet columns that meet there and are open
    /// to this one. `None` over a dry column.
    fn corners(&self, w: IVec3, memo: &mut Levels) -> Known<Option<[i32; 4]>> {
        let Some(own) = self.level(w, memo)? else { return Ok(None) };
        let mut out = [own; 4];
        let mut sides = [(false, false); 2];
        let mut beside = [(None, None); 2];
        for (i, d) in [-1, 1].into_iter().enumerate() {
            let (x, z) = (IVec3::X * d, IVec3::Z * d);
            sides[i] = (self.face(w, x)? > 0, self.face(w, z)? > 0);
            beside[i] = (if sides[i].0 { self.level(w + x, memo)? } else { None }, if sides[i].1 { self.level(w + z, memo)? } else { None });
        }
        for (i, (dx, dz)) in [(-1, -1), (1, -1), (-1, 1), (1, 1)].into_iter().enumerate() {
            let (ex, ez) = (IVec3::X * dx, IVec3::Z * dz);
            let (ix, iz) = ((dx + 1) as usize / 2, (dz + 1) as usize / 2);
            let (ox, oz) = (sides[ix].0, sides[iz].1);
            let around = (ox && self.face(w + ex, ez)? > 0) || (oz && self.face(w + ez, ex)? > 0);
            let corner = if around { self.level(w + ex + ez, memo)? } else { None };
            let (mut sum, mut count) = (own, 1);
            for l in [beside[ix].0, beside[iz].1, corner].into_iter().flatten() {
                sum += l;
                count += 1;
            }
            out[i] = sum.div_euclid(count);
        }
        Ok(Some(out))
    }

    /// As `connected` in [`Water::column_current`]: `w` is full and the
    /// water over it presses on it, so the two move as one.
    fn presses(&self, w: IVec3) -> Known<bool> {
        let up = w + IVec3::Y;
        let down = &self.water.down;
        Ok(self.vol(w) > 0
            && self.vol(up) > 0
            && self.vol(w) >= self.cap(w)?
            && !down.contains_key(&w)
            && !down.contains_key(&up)
            && self.face(w, IVec3::Y)? > 0)
    }

    /// The lowest and highest cell of the column of water that moves as
    /// one with `seed` (see [`Water::column_current`]), or `None` where the
    /// current of `seed` is not shared out.
    pub(super) fn column(&self, seed: IVec3) -> Known<Option<(i32, i32)>> {
        if self.vol(seed) == 0 || self.water.down.contains_key(&seed) {
            return Ok(None);
        }
        let (mut lo, mut hi) = (seed, seed);
        while self.presses(lo - IVec3::Y)? {
            lo -= IVec3::Y;
        }
        while self.presses(hi)? {
            hi += IVec3::Y;
        }
        Ok((lo != hi).then_some((lo.y, hi.y)))
    }

    /// What `w` is to show.
    pub(super) fn shown(&self, w: IVec3, memo: &mut Levels) -> Known<Shown> {
        let water = self.water;
        if water.down.contains_key(&w) {
            return Ok(Shown::Falling);
        }
        // each layer of open sub-cells shows a flat surface at its fill
        // height (rounded to whole cell rows), so a slowly sinking surface
        // does not break up into stripes of full and empty sub-cells
        let g = self.geo(w)?;
        let v = self.vol(w) as i32;
        let (lo_cap, hi_cap) = (g.lo as i32 * UNIT as i32, g.hi as i32 * UNIT as i32);
        let rows = |amount: i32, cap: i32| if cap == 0 { 0 } else { (amount.clamp(0, cap) * SIDE + cap) / (2 * cap) };
        let rows = (rows(v, lo_cap), rows(v - lo_cap, hi_cap));
        // Over open ground the surface is one slope through the levels of
        // the columns around a cell and not a flat step in each.
        let slope = if g.lo == 4 && g.hi == 4 { self.corners(w, memo)? } else { None };
        Ok(Shown::Still(match slope {
            Some(corners) => Still::slope(corners.map(|level| (level + 8).div_euclid(16) - w.y * SIDE)),
            None => Still::flat(rows),
        }))
    }
}
