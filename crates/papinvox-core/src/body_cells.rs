//! The cells of a rigid body: 8³ bricks over its box, the empty ones not
//! stored. A felled tree's box is mostly air (a tenth of a plane tree's
//! box is wood and leaves).

use crate::bits::{and, any, block, cells, Bits, NONE};
use crate::world::{MaterialId, AIR};
use glam::IVec3;
use std::ops::{Index, IndexMut};
use std::sync::{Arc, OnceLock};

const B: i32 = 8;
const CELLS: usize = 512;

/// So many bricks are shared or copied together: 32 KB of cells.
const PAGE: usize = 32;

/// The bricks of a body, a page after the other. What draws it, what looks
/// for its cracks and what it was a tick ago all have the same pages: a house
/// is 25 MB of cells, and only the pages that something is taken out of are
/// written once more.
#[derive(Clone, Debug, Default)]
struct Bricks {
    pages: Vec<Arc<Vec<[MaterialId; CELLS]>>>,
    len: usize,
}

impl Bricks {
    /// As many as `n`, as `brick` makes them.
    fn of(n: usize, brick: impl Fn(usize) -> [MaterialId; CELLS] + Sync + Send) -> Self {
        let first: Vec<usize> = (0..n).step_by(PAGE).collect();
        let page = |&k: &usize| Arc::new((k..n.min(k + PAGE)).map(&brick).collect());
        // (a few are not worth waking anybody for)
        let pages = if first.len() < 2 * PAGE {
            first.iter().map(page).collect()
        } else {
            crate::crew::batches(&first, |some| some.iter().map(page).collect::<Vec<_>>()).concat()
        };
        Self { pages, len: n }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn push(&mut self, brick: [MaterialId; CELLS]) {
        if self.len.is_multiple_of(PAGE) {
            self.pages.push(Arc::new(Vec::with_capacity(if self.len == 0 { 1 } else { PAGE })));
        }
        Arc::make_mut(self.pages.last_mut().expect("there is room")).push(brick);
        self.len += 1;
    }
}

impl Index<usize> for Bricks {
    type Output = [MaterialId; CELLS];
    #[inline]
    fn index(&self, k: usize) -> &Self::Output {
        &self.pages[k / PAGE][k % PAGE]
    }
}

impl IndexMut<usize> for Bricks {
    #[inline]
    fn index_mut(&mut self, k: usize) -> &mut Self::Output {
        &mut Arc::make_mut(&mut self.pages[k / PAGE])[k % PAGE]
    }
}

/// A body's cells over the box `0..dims`, x fastest, then y, then z.
#[derive(Clone, Debug, Default)]
pub struct BodyCells {
    dims: IVec3,
    /// Bricks per axis.
    nb: IVec3,
    /// Per brick: 0 = all air, else 1 + index into `bricks`.
    slots: Vec<u32>,
    bricks: Bricks,
    /// The cells of each of `bricks` that are not air: what most who go over
    /// a big body need, at a sixteenth of the memory.
    filled: Vec<Bits>,
    /// Where each of `bricks` is, in the order of `slots`: made when it is
    /// first asked for. (A felled tree has millions of slots, nearly all of
    /// them empty, and something looks at its bricks every tick.)
    order: OnceLock<Vec<(IVec3, u32)>>,
}

/// The same cells (however the bricks are stored).
impl PartialEq for BodyCells {
    fn eq(&self, o: &Self) -> bool {
        self.dims == o.dims && self.iter().eq(o.iter())
    }
}

impl BodyCells {
    /// All air.
    pub fn new(dims: IVec3) -> Self {
        let dims = dims.max(IVec3::ZERO);
        let nb = (dims + IVec3::splat(B - 1)) / B;
        Self { dims, nb, slots: vec![0; nb.element_product() as usize], bricks: Bricks::default(), filled: vec![], order: OnceLock::new() }
    }

    /// From cells in storage order.
    pub fn from_dense(dims: IVec3, cells: &[MaterialId]) -> Self {
        let mut g = Self::new(dims);
        for z in 0..dims.z {
            for y in 0..dims.y {
                let at = ((y + z * dims.y) * dims.x) as usize;
                for (x, &m) in cells[at..at + dims.x as usize].iter().enumerate() {
                    if m != AIR {
                        g.set(IVec3::new(x as i32, y, z), m);
                    }
                }
            }
        }
        g
    }

    /// From its bricks: the place of each among them and its cells that are
    /// not air, and all of its cells by its number.
    pub(crate) fn of_bricks(
        dims: IVec3,
        at: impl Iterator<Item = IVec3>,
        filled: Vec<Bits>,
        brick: impl Fn(usize) -> [MaterialId; CELLS] + Sync + Send,
    ) -> Self {
        let mut g = Self::new(dims);
        for (k, at) in (1..).zip(at) {
            let slot = g.slot(at * B);
            g.slots[slot] = k;
        }
        Self { bricks: Bricks::of(filled.len(), brick), filled, ..g }
    }

    pub fn dims(&self) -> IVec3 {
        self.dims
    }

    /// Cells in the box.
    pub fn len(&self) -> usize {
        self.dims.element_product() as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes held (the stored bricks and the brick table).
    pub fn bytes(&self) -> usize {
        self.bricks.len() * (CELLS * 2 + size_of::<Bits>()) + self.slots.len() * 4
    }

    #[inline]
    fn slot(&self, c: IVec3) -> usize {
        let b = c / B;
        (b.x + self.nb.x * (b.y + self.nb.y * b.z)) as usize
    }

    #[inline]
    fn inner(c: IVec3) -> usize {
        ((c.x & 7) + ((c.y & 7) << 3) + ((c.z & 7) << 6)) as usize
    }

    /// The cell at `c` (inside the box).
    #[inline]
    pub fn get(&self, c: IVec3) -> MaterialId {
        match self.slots[self.slot(c)] {
            0 => AIR,
            k => self.bricks[k as usize - 1][Self::inner(c)],
        }
    }

    /// Set the cell at `c` (inside the box).
    #[inline]
    pub fn set(&mut self, c: IVec3, m: MaterialId) {
        let s = self.slot(c);
        let k = match self.slots[s] {
            0 if m == AIR => return,
            0 => {
                self.bricks.push([AIR; CELLS]);
                self.filled.push(NONE);
                self.order.take();
                self.slots[s] = self.bricks.len() as u32;
                self.bricks.len() - 1
            }
            k => k as usize - 1,
        };
        let i = Self::inner(c);
        self.bricks[k][i] = m;
        let (layer, bit) = (&mut self.filled[k][i / 64], 1 << (i % 64));
        *layer = if m == AIR { *layer & !bit } else { *layer | bit };
    }

    /// Take these cells out of the brick at `at` (by its place among them).
    pub(crate) fn clear(&mut self, at: IVec3, cells: &Bits) {
        let slot = self.slot(at * B);
        let Some(k) = (self.slots[slot] as usize).checked_sub(1) else { return };
        for (z, gone) in cells.iter().enumerate() {
            self.filled[k][z] &= !gone;
            let mut gone = *gone;
            while gone != 0 {
                self.bricks[k][64 * z + gone.trailing_zeros() as usize] = AIR;
                gone &= gone - 1;
            }
        }
    }

    /// Set the cell at `c` and return what was there.
    pub fn replace(&mut self, c: IVec3, m: MaterialId) -> MaterialId {
        let old = self.get(c);
        self.set(c, m);
        old
    }

    /// The brick with corner `o` (a multiple of 8): its 512 cells, x
    /// fastest, then y, then z (cells past the box are air). None: all air.
    pub fn brick(&self, o: IVec3) -> Option<&[MaterialId; CELLS]> {
        match self.slots[self.slot(o)] {
            0 => None,
            k => Some(&self.bricks[k as usize - 1]),
        }
    }

    /// The bricks with a stored one there: their places, and where they are.
    fn stored(&self) -> impl ExactSizeIterator<Item = (IVec3, usize)> + '_ {
        let nb = self.nb;
        let place = |i: i32| IVec3::new(i % nb.x, i / nb.x % nb.y, i / nb.x / nb.y);
        let look = || self.slots.iter().enumerate().filter(|(_, &k)| k != 0).map(|(i, &k)| (place(i as i32), k - 1)).collect();
        self.order.get_or_init(look).iter().map(|&(at, k)| (at, k as usize))
    }

    /// The places of the stored bricks among the bricks, in order (cells
    /// were taken out of some: they may be all air by now).
    pub(crate) fn places(&self) -> impl ExactSizeIterator<Item = IVec3> + '_ {
        self.stored().map(|(at, _)| at)
    }

    /// Bricks along each axis.
    pub(crate) fn extent(&self) -> IVec3 {
        self.nb
    }

    /// The bricks with cells in them in the row of `n` from the one at
    /// `at` (by its place among them) along x, as [`Self::masks`] has them.
    pub(crate) fn masks_along(&self, at: IVec3, n: i32) -> impl Iterator<Item = (IVec3, &Bits)> + '_ {
        let from = self.slot(at * B);
        let row = &self.slots[from..from + n.min(self.nb.x - at.x) as usize];
        (0..).zip(row).filter(|(_, &k)| k != 0).map(move |(x, &k)| (at + IVec3::X * x, &self.filled[k as usize - 1])).filter(|(_, cells)| any(cells))
    }

    /// The cells that are not air in the brick at `at` (by its place among
    /// them; none if it is outside the box).
    pub(crate) fn mask(&self, at: IVec3) -> Bits {
        if at.cmplt(IVec3::ZERO).any() || at.cmpge(self.nb).any() {
            return NONE;
        }
        match self.slots[self.slot(at * B)] {
            0 => NONE,
            k => self.filled[k as usize - 1],
        }
    }

    /// Every stored brick, by its place among the bricks (see [`Self::brick`]).
    pub(crate) fn bricks(&self) -> impl Iterator<Item = (IVec3, &[MaterialId; CELLS])> + '_ {
        self.stored().map(|(at, k)| (at, &self.bricks[k]))
    }

    /// Every brick with cells in it, by its place among the bricks: the
    /// cells that are not air, one word per layer z with bit x + 8 y.
    pub fn masks(&self) -> impl Iterator<Item = (IVec3, Bits)> + '_ {
        self.stored().map(|(at, k)| (at, self.filled[k])).filter(|(_, cells)| any(cells))
    }

    /// Does row (y, z) hold any stored brick? (False: it is all air.)
    pub fn row_stored(&self, y: i32, z: i32) -> bool {
        let at = (self.nb.x * (y / B + self.nb.y * (z / B))) as usize;
        self.slots[at..at + self.nb.x as usize].iter().any(|&k| k != 0)
    }

    /// Row (y, z) into `out` (`dims.x` cells); false if it is all air for
    /// want of a stored brick (`out` is filled with air then too).
    pub fn row(&self, y: i32, z: i32, out: &mut [MaterialId]) -> bool {
        let at = (self.nb.x * (y / B + self.nb.y * (z / B))) as usize;
        let inner = (((y & 7) << 3) + ((z & 7) << 6)) as usize;
        let mut any = false;
        for (bx, &k) in self.slots[at..at + self.nb.x as usize].iter().enumerate() {
            let x0 = bx * B as usize;
            let w = (self.dims.x as usize - x0).min(B as usize);
            let dst = &mut out[x0..x0 + w];
            match k {
                0 => dst.fill(AIR),
                k => {
                    dst.copy_from_slice(&self.bricks[k as usize - 1][inner..inner + w]);
                    any = true;
                }
            }
        }
        any
    }

    /// Solid cells ordered by y, then z, then x.
    pub fn solid_yzx(&self) -> impl Iterator<Item = (IVec3, MaterialId)> + '_ {
        let d = self.dims;
        let mut row = vec![AIR; d.x.max(0) as usize];
        // the row in `row` and the cursor in it; the next row to read
        let (mut cur, mut x) = (IVec3::ZERO, row.len());
        let (mut ny, mut nz) = (0, 0);
        std::iter::from_fn(move || loop {
            while x < row.len() {
                let m = row[x];
                x += 1;
                if m != AIR {
                    return Some((IVec3::new(x as i32 - 1, cur.y, cur.z), m));
                }
            }
            if ny >= d.y || d.x <= 0 || d.z <= 0 {
                return None;
            }
            cur = IVec3::new(0, ny, nz);
            x = if self.row(ny, nz, &mut row) { 0 } else { row.len() };
            nz += 1;
            if nz == d.z {
                nz = 0;
                ny += 1;
            }
        })
    }

    /// Every cell in storage order.
    pub fn iter(&self) -> impl Iterator<Item = MaterialId> + '_ {
        let d = self.dims;
        let mut row = vec![AIR; d.x as usize];
        (0..d.z).flat_map(move |z| (0..d.y).map(move |y| (y, z))).flat_map(move |(y, z)| {
            self.row(y, z, &mut row);
            row.clone().into_iter()
        })
    }

    /// Solid (not air) cells in storage order.
    pub fn solid(&self) -> Vec<(IVec3, MaterialId)> {
        let d = self.dims;
        let mut row = vec![AIR; d.x as usize];
        let mut out = vec![];
        for z in 0..d.z {
            for y in 0..d.y {
                if self.row(y, z, &mut row) {
                    out.extend(row.iter().enumerate().filter(|(_, &m)| m != AIR).map(|(x, &m)| (IVec3::new(x as i32, y, z), m)));
                }
            }
        }
        out
    }

    /// Take `part` (cells of some of its bricks, by their places) out, as the
    /// cells of a box `min..min + dims` round it.
    pub(crate) fn take(&mut self, part: &[(IVec3, Bits)], min: IVec3, dims: IVec3) -> Self {
        if min % B != IVec3::ZERO {
            let mut g = Self::new(dims);
            for &(at, own) in part {
                cells(own).for_each(|c| g.set(at * B + c - min, self.replace(at * B + c, AIR)));
            }
            return g;
        }
        let out = self.copy(part, min / B, dims);
        part.iter().for_each(|(at, own)| self.clear(*at, own));
        out
    }

    /// `part` (cells of some of its bricks, by their places) by itself, in a
    /// box from the brick `first` on.
    fn copy(&self, part: &[(IVec3, Bits)], first: IVec3, dims: IVec3) -> Self {
        Self::of_bricks(dims, part.iter().map(|p| p.0 - first), part.iter().map(|p| p.1).collect(), |k| {
            let (at, own) = &part[k];
            let mut cells = *self.brick(at * B).expect("a stored brick");
            crate::bits::keep(&mut cells, own);
            cells
        })
    }

    /// The cells of the box `min..min + dims` (inside this one).
    pub fn crop(&self, min: IVec3, dims: IVec3) -> Self {
        if min % B == IVec3::ZERO {
            let inside = |(at, own): (IVec3, Bits)| {
                let own = and(&own, &block((min - at * B).max(IVec3::ZERO), (min + dims - at * B).min(IVec3::splat(B))));
                any(&own).then_some((at, own))
            };
            return self.copy(&self.masks().filter_map(inside).collect::<Vec<_>>(), min / B, dims);
        }
        let mut g = Self::new(dims);
        let mut row = vec![AIR; self.dims.x as usize];
        for z in 0..dims.z {
            for y in 0..dims.y {
                if self.row(min.y + y, min.z + z, &mut row) {
                    for x in 0..dims.x {
                        let m = row[(min.x + x) as usize];
                        if m != AIR {
                            g.set(IVec3::new(x, y, z), m);
                        }
                    }
                }
            }
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_rows_bricks_and_crops() {
        let dims = IVec3::new(19, 10, 13);
        let at = |c: IVec3| ((c.x * 7 + c.y * 3 + c.z * 5) % 11 == 0) as MaterialId * (1 + (c.x % 3) as MaterialId);
        let mut dense = vec![];
        for z in 0..dims.z {
            for y in 0..dims.y {
                for x in 0..dims.x {
                    dense.push(at(IVec3::new(x, y, z)));
                }
            }
        }
        let g = BodyCells::from_dense(dims, &dense);
        assert_eq!(g.iter().collect::<Vec<_>>(), dense);
        let mut row = vec![0; dims.x as usize];
        for z in 0..dims.z {
            for y in 0..dims.y {
                g.row(y, z, &mut row);
                assert_eq!(row, dense[((y + z * dims.y) * dims.x) as usize..][..dims.x as usize]);
            }
        }
        for (min, size) in [([3, 2, 5], [9, 8, 8]), ([8, 0, 8], [9, 7, 5]), ([0, 8, 0], [19, 2, 13])].map(|(a, b)| (IVec3::from(a), IVec3::from(b))) {
            let c = g.crop(min, size);
            let want: Vec<_> = (0..size.element_product()).map(|i| at(min + IVec3::new(i % size.x, i / size.x % size.y, i / size.x / size.y))).collect();
            assert_eq!(c.iter().collect::<Vec<_>>(), want);
            assert_eq!(c.masks().map(|m| crate::bits::count(&m.1)).sum::<usize>(), want.iter().filter(|&&m| m != AIR).count());
        }
        let c = g.crop(IVec3::new(3, 2, 5), IVec3::new(9, 8, 8));
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..9 {
                    assert_eq!(c.get(IVec3::new(x, y, z)), at(IVec3::new(x + 3, y + 2, z + 5)));
                }
            }
        }
        let solid = g.solid();
        assert_eq!(solid.len(), dense.iter().filter(|&&m| m != AIR).count());
        let mut yzx = solid.clone();
        yzx.sort_by_key(|(c, _)| (c.y, c.z, c.x));
        assert_eq!(g.solid_yzx().collect::<Vec<_>>(), yzx);
        let mut masked: Vec<IVec3> = vec![];
        for (b, bits) in g.masks() {
            masked.extend((0..512).filter(|i| bits[i / 64] >> (i % 64) & 1 != 0).map(|i| b * B + IVec3::new(i as i32 % 8, i as i32 / 8 % 8, i as i32 / 64)));
        }
        let mut rows = vec![];
        for (y, z) in (0..2).flat_map(|z| (0..2).map(move |y| (y, z))) {
            rows.extend([0, 2].into_iter().flat_map(|x| g.masks_along(IVec3::new(x, y, z), 2)).map(|(b, bits)| (b, *bits)));
        }
        assert!(rows.into_iter().eq(g.masks()));
        masked.sort_by_key(|c| (c.y, c.z, c.x));
        assert!(masked.iter().eq(yzx.iter().map(|(c, _)| c)));
        assert!(BodyCells::new(IVec3::splat(40)).bytes() < 1024);
    }

    /// A copy of a big body shares what neither of the two has changed.
    #[test]
    fn a_cut_copies_only_the_pages_it_is_in() {
        let dims = IVec3::splat(80);
        let is = BodyCells::from_dense(dims, &vec![3; 80 * 80 * 80]);
        assert_eq!((is.bricks.len(), is.bricks.pages.len()), (1000, 1000usize.div_ceil(PAGE)));
        let mut cut = is.clone();
        cut.clear(IVec3::ZERO, &crate::bits::ALL);
        cut.set(IVec3::splat(79), 5);
        let own = cut.bricks.pages.iter().zip(&is.bricks.pages).filter(|(a, b)| !Arc::ptr_eq(a, b)).count();
        assert_eq!(own, 2);
        assert_eq!((is.get(IVec3::ZERO), is.get(IVec3::splat(79)), cut.get(IVec3::ZERO), cut.get(IVec3::splat(79))), (3, 3, AIR, 5));
        // and one that is made on many threads is the same as one cell by cell
        assert!(is.crop(IVec3::ZERO, dims) == is && Bricks::of(5000, |k| [k as MaterialId; CELLS])[4321][7] == 4321);
    }
}
