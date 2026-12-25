//! Casts: forms of any size and shape, like a wall drawn round a yard, to be
//! put into the world whole ([`crate::sim::Command::Raise`]).
//!
//! A cast is kept by the bricks of the world's own grid, and each kind of
//! brick only once: what is large, thin and at an angle takes no more than
//! its own bricks, where the box round it as a [`crate::prefab::Prefab`]
//! would hold a hundred times as many cells of air. Besides the cells it
//! puts there a cast may clear others, so that earth is dug out and a floor
//! laid in its place in one step.

use crate::bits::{self, Bits, NONE};
use crate::fasthash::{CellHasher, FastMap};
use crate::world::{Brick, MaterialId, AIR, BRICK, CELLS_PER_BRICK};
use glam::IVec3;
use std::hash::Hasher;

/// One brick of a cast while it is worked out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stock {
    /// What its cells become, x fastest, then y, then z; air leaves the
    /// world as it is.
    pub cells: [MaterialId; CELLS_PER_BRICK],
    /// The cells to clear, a word for each z, bit x + 8 y. (One that gets
    /// something anyway need not be.)
    pub cut: [u64; BRICK as usize],
}

impl Stock {
    pub const EMPTY: Self = Self { cells: [AIR; CELLS_PER_BRICK], cut: NONE };

    /// Where the cell `p` of a brick (each from 0 to 7) is in it.
    #[inline]
    pub fn index(p: IVec3) -> usize {
        (p.x + BRICK * (p.y + BRICK * p.z)) as usize
    }

    #[inline]
    pub fn set(&mut self, p: IVec3, m: MaterialId) {
        self.cells[Self::index(p)] = m;
    }

    #[inline]
    pub fn clear(&mut self, p: IVec3) {
        self.cut[p.z as usize] |= 1 << (p.x + BRICK * p.y);
    }

    /// The cells it fills.
    pub fn solid(&self) -> [u64; BRICK as usize] {
        bits::filled(&self.cells)
    }

    /// Leave only these cells as they are in it, and none of the others.
    pub fn keep(&mut self, cells: &[u64; BRICK as usize]) {
        for (z, (row, cut)) in self.cells.chunks_exact_mut(64).zip(&mut self.cut).enumerate() {
            *cut &= cells[z];
            if cells[z] != u64::MAX {
                row.iter_mut().enumerate().filter(|(i, _)| cells[z] >> i & 1 == 0).for_each(|(_, m)| *m = AIR);
            }
        }
    }
}

/// A kind of brick in a cast.
#[derive(Clone, Debug, PartialEq)]
pub struct Form {
    pub cells: Brick,
    pub cut: [u64; BRICK as usize],
}

impl Form {
    /// None when it does nothing.
    fn of(mut stock: Stock) -> Option<Self> {
        let solid = stock.solid();
        stock.cut = bits::less(&stock.cut, &solid);
        (bits::any(&solid) || bits::any(&stock.cut)).then(|| Self { cells: Brick::of(&stock.cells), cut: stock.cut })
    }

    fn hash(&self) -> u64 {
        let mut h = CellHasher::default();
        match &self.cells {
            Brick::Packed(p) => p.words.iter().for_each(|&w| h.write_u32(w)),
            other => h.write_u32(u32::from(other.get(0))),
        }
        self.cut.iter().for_each(|&w| h.write_u64(w));
        h.finish()
    }

    /// Spread out to be changed.
    pub fn stock(&self) -> Stock {
        Stock { cells: self.cells.cells_of(&[u64::MAX; BRICK as usize]), cut: self.cut }
    }

    /// The cells it fills.
    pub fn solid(&self) -> [u64; BRICK as usize] {
        self.cells.bits_where(&|_| true)
    }
}

/// A form of any size (see the [module](self)).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cast {
    forms: Vec<Form>,
    /// The bricks and the kind of each, in z, y, x order.
    parts: Vec<(IVec3, u32)>,
}

fn order(b: IVec3) -> [i32; 3] {
    [b.z, b.y, b.x]
}

impl Cast {
    /// Work out the brick at each of `bricks` (brick coordinates) with
    /// `paint`, which gets its place and an empty stock. The work is shared
    /// out; from the same `paint` comes the same cast.
    pub fn draw(bricks: &[IVec3], paint: impl Fn(IVec3, &mut Stock) + Sync) -> Self {
        let of = |&b: &IVec3| {
            let mut stock = Stock::EMPTY;
            paint(b, &mut stock);
            Form::of(stock).map(|f| (b, f.hash(), f))
        };
        Self::gathered(crate::crew::batches(bricks, |some| some.iter().filter_map(of).collect::<Vec<_>>()).into_iter().flatten())
    }

    /// The same for what is worked out several bricks at a time, like all
    /// those over one place on the ground: `paint` hands over what it makes
    /// of each of `of`. No brick may come from two of them.
    pub fn gather<T: Sync>(of: &[T], paint: impl Fn(&T, &mut Vec<(IVec3, Stock)>) + Sync) -> Self {
        let made = crate::crew::batches(of, |some| {
            let (mut all, mut each) = (vec![], vec![]);
            for t in some {
                paint(t, &mut each);
                all.extend(each.drain(..).filter_map(|(b, stock)| Form::of(stock).map(|f| (b, f.hash(), f))));
            }
            all
        });
        Self::gathered(made.into_iter().flatten())
    }

    /// Cut up into casts of `most` bricks, the first in the order of `rank`
    /// first: what is large goes up over several ticks.
    pub fn slices<K: Ord>(&self, most: usize, rank: impl Fn(IVec3) -> K) -> Vec<Self> {
        let mut parts = self.parts.clone();
        parts.sort_by_key(|p| rank(p.0));
        let slice = |some: &[(IVec3, u32)]| {
            let mut kinds: FastMap<u32, u32> = FastMap::default();
            let mut out = Self::default();
            for &(b, i) in some {
                let new = out.forms.len() as u32;
                let kind = *kinds.entry(i).or_insert(new);
                if kind == new {
                    out.forms.push(self.forms[i as usize].clone());
                }
                out.parts.push((b, kind));
            }
            out.sort();
            out
        };
        parts.chunks(most.max(1)).map(slice).collect()
    }

    /// A cast of these bricks. Each may be there once.
    pub fn of(bricks: impl IntoIterator<Item = (IVec3, Stock)>) -> Self {
        Self::gathered(bricks.into_iter().filter_map(|(b, stock)| Form::of(stock).map(|f| (b, f.hash(), f))))
    }

    /// All of these in one; no two have a brick in common.
    pub fn joined(casts: &[Self]) -> Self {
        Self::gathered(casts.iter().flat_map(Self::bricks).map(|(b, f)| (b, f.hash(), f.clone())))
    }

    /// Of bricks with the hashes of their forms.
    fn gathered(bricks: impl Iterator<Item = (IVec3, u64, Form)>) -> Self {
        let mut out = Self::default();
        let mut known: FastMap<u64, u32> = FastMap::default();
        for (at, mut hash, form) in bricks {
            let kind = loop {
                match known.get(&hash) {
                    Some(&i) if out.forms[i as usize] == form => break i,
                    // (two that differ and have one hash)
                    Some(_) => hash = hash.wrapping_add(1),
                    None => {
                        out.forms.push(form);
                        known.insert(hash, out.forms.len() as u32 - 1);
                        break out.forms.len() as u32 - 1;
                    }
                }
            };
            out.parts.push((at, kind));
        }
        out.sort();
        out
    }

    fn sort(&mut self) {
        self.parts.sort_unstable_by_key(|p| order(p.0));
        debug_assert!(self.parts.windows(2).all(|w| w[0].0 != w[1].0), "a brick is there twice");
    }

    /// The kinds of brick in it.
    pub fn forms(&self) -> &[Form] {
        &self.forms
    }

    /// Its bricks and the number of the form of each, in z, y, x order.
    pub fn parts(&self) -> &[(IVec3, u32)] {
        &self.parts
    }

    /// Its bricks and what each is.
    pub fn bricks(&self) -> impl ExactSizeIterator<Item = (IVec3, &Form)> {
        self.parts.iter().map(|&(b, i)| (b, &self.forms[i as usize]))
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// The box of cells round its bricks, half open.
    pub fn bounds(&self) -> (IVec3, IVec3) {
        let (lo, hi) = self.parts.iter().fold((IVec3::MAX, IVec3::MIN), |(lo, hi), p| (lo.min(p.0), hi.max(p.0 + 1)));
        if self.is_empty() {
            return (IVec3::ZERO, IVec3::ZERO);
        }
        (lo * BRICK, hi * BRICK)
    }

    /// The brick at `b` (brick coordinates).
    pub fn brick(&self, b: IVec3) -> Option<&Form> {
        let i = self.parts.binary_search_by_key(&order(b), |p| order(p.0)).ok()?;
        Some(&self.forms[self.parts[i].1 as usize])
    }

    /// What it puts into the cell `p`.
    pub fn get(&self, p: IVec3) -> MaterialId {
        let size = IVec3::splat(BRICK);
        self.brick(p.div_euclid(size)).map_or(AIR, |f| f.cells.get(Stock::index(p.rem_euclid(size))))
    }

    /// How many cells it fills, and how many it only clears.
    pub fn count(&self) -> (usize, usize) {
        let each: Vec<_> = self.forms.iter().map(|f| (bits::count(&f.solid()), bits::count(&f.cut))).collect();
        self.parts.iter().map(|p| each[p.1 as usize]).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }

    /// The same, moved by whole bricks.
    pub fn moved(&self, by: IVec3) -> Self {
        Self { forms: self.forms.clone(), parts: self.parts.iter().map(|&(b, i)| (b + by, i)).collect() }
    }

    /// Bytes it takes up.
    pub fn bytes(&self) -> usize {
        let of = |f: &Form| size_of::<Form>() + if let Brick::Packed(p) = &f.cells { 4 * p.words.len() } else { 0 };
        self.forms.iter().map(of).sum::<usize>() + self.parts.len() * size_of::<(IVec3, u32)>()
    }

    /// Rebuild it from its parts as [`Self::parts`] and [`Self::forms`] give
    /// them.
    pub(crate) fn from_parts(forms: Vec<Form>, parts: Vec<(IVec3, u32)>) -> Result<Self, String> {
        if parts.iter().any(|p| p.1 as usize >= forms.len()) {
            return Err("a brick of a cast has no form".into());
        }
        if !parts.windows(2).all(|w| order(w[0].0) < order(w[1].0)) {
            return Err("the bricks of a cast are out of order".into());
        }
        Ok(Self { forms, parts })
    }

    /// What it does, as the patches of its bricks in their order.
    pub(crate) fn patches(&self) -> Vec<crate::world::Patch> {
        let of = |f: &Form| -> Vec<(MaterialId, Bits)> {
            let clear = Some((AIR, f.cut)).filter(|c| bits::any(&c.1));
            clear.into_iter().chain(bits::kinds(&f.stock().cells)).collect()
        };
        let each: Vec<_> = self.forms.iter().map(of).collect();
        let all =
            self.parts.iter().flat_map(|&(brick, i)| each[i as usize].iter().map(move |&(material, cells)| crate::world::Patch { brick, cells, material }));
        all.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids;

    /// A ball of stone in a hollow of its own.
    fn ball(r: i32) -> Cast {
        let reach = r / BRICK + 1;
        let bricks: Vec<IVec3> =
            (-reach..=reach).flat_map(|z| (-reach..=reach).flat_map(move |y| (-reach..=reach).map(move |x| IVec3::new(x, y, z)))).collect();
        Cast::draw(&bricks, |b, out| {
            for i in 0..CELLS_PER_BRICK as i32 {
                let p = IVec3::new(i % BRICK, i / BRICK % BRICK, i / (BRICK * BRICK));
                let d = (b * BRICK + p).as_vec3().length();
                if d < r as f32 - 4. {
                    out.set(p, ids::STONE);
                } else if d < r as f32 {
                    out.clear(p);
                }
            }
        })
    }

    #[test]
    fn a_cast_keeps_each_kind_of_brick_once_and_finds_its_cells() {
        let c = ball(40);
        assert!(c.forms().len() < c.parts().len(), "the inside is all alike");
        assert_eq!((c.get(IVec3::ZERO), c.get(IVec3::X * 35), c.get(IVec3::X * 38)), (ids::STONE, ids::STONE, AIR));
        let inside = c.brick(IVec3::ZERO).unwrap();
        assert_eq!(inside.cells, Brick::Uniform(ids::STONE));
        let rim = c.brick(IVec3::X * 4).unwrap();
        assert_eq!(rim.cut[0] >> 6 & 1, 1, "cleared round it");
        assert_eq!(rim.cut[0] & 1, 0);
        let (lo, hi) = c.bounds();
        assert_eq!((lo, hi), (IVec3::splat(-40), IVec3::splat(40)));
        let filled =
            (lo.z..hi.z).flat_map(|z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| IVec3::new(x, y, z)))).filter(|&p| c.get(p) != AIR).count();
        assert_eq!(c.count().0, filled);
        assert_eq!(c.moved(IVec3::Y * 3).get(IVec3::Y * 24), ids::STONE);
        // the same from any number of pieces
        let halves: Vec<Cast> = [0, 1].map(|half| Cast::of(c.bricks().filter(|b| (b.0.x >= 0) == (half == 0)).map(|(b, f)| (b, f.stock())))).into();
        let again = Cast::joined(&halves);
        assert!(again.bricks().eq(c.bricks()));
        // and cut up from the bottom to the top
        let slices = c.slices(100, |b| b.y);
        assert_eq!(slices.len(), c.parts().len().div_ceil(100));
        let heights: Vec<_> = slices.iter().map(|s| (s.bounds().0.y, s.bounds().1.y)).collect();
        assert!(heights.windows(2).all(|w| w[0].0 <= w[1].0 && w[0].1 <= w[1].1));
        assert!(Cast::joined(&slices).bricks().eq(c.bricks()));
        let columns: Vec<(i32, i32)> = (-6..6).flat_map(|z| (-6..6).map(move |x| (x, z))).collect();
        let gathered = Cast::gather(&columns, |&(x, z), out| {
            out.extend((-6..6).filter_map(|y| c.brick(IVec3::new(x, y, z)).map(|f| (IVec3::new(x, y, z), f.stock()))));
        });
        assert!(gathered.bricks().eq(c.bricks()));
    }

    #[test]
    fn a_stock_is_cut_down_to_some_of_its_cells() {
        let mut s = Stock::EMPTY;
        s.cells.fill(ids::STONE);
        s.cut = [u64::MAX; 8];
        let mut some = NONE;
        some[2] = 0b101;
        s.keep(&some);
        assert_eq!((bits::count(&s.solid()), s.cut), (2, some));
        assert_eq!(s.cells[128..131], [ids::STONE, AIR, ids::STONE]);
    }
}
