//! Cells by the brick: a word for each of its eight layers along z, with bit
//! x + 8 y. The search asks after a brick's cells all at once.

use super::carries;
use crate::bits::{and, any, cells, count, fold, less, or, rows, Bits, ALL, NONE};
use crate::fasthash::FastMap;
use crate::material::is_foliage;
use crate::world::{Brick, MaterialId, World, BRICK};
use glam::IVec3;

/// The cells of a layer with x = 0 and with x = 7.
const X0: u64 = 0x0101_0101_0101_0101;
const X7: u64 = X0 << 7;

/// The ways to a cell's six neighbours, down first.
pub(crate) const WAYS: [IVec3; 6] = [IVec3::NEG_Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z, IVec3::Y];
/// The way back from each.
const BACK: [usize; 6] = [5, 2, 1, 4, 3, 0];

/// The first cell of `m` alone.
pub(super) fn first(m: &Bits) -> Option<Bits> {
    let z = m.iter().position(|&w| w != 0)?;
    let mut one = NONE;
    one[z] = m[z] & m[z].wrapping_neg();
    Some(one)
}

/// The neighbours of `m` in its own brick.
#[inline]
pub(super) fn grow(m: &Bits) -> Bits {
    std::array::from_fn(|z| {
        let w = m[z];
        let sides = if z > 0 { m[z - 1] } else { 0 } | if z < 7 { m[z + 1] } else { 0 };
        (w & !X7) << 1 | (w & !X0) >> 1 | w << 8 | w >> 8 | sides
    })
}

/// The neighbours of `m` in the next brick, the way [`WAYS`]`[way]`.
#[inline]
pub(crate) fn spill(m: &Bits, way: usize) -> Bits {
    match way {
        0 => m.map(|w| w << 56),
        1 => m.map(|w| (w & X7) >> 7),
        2 => m.map(|w| (w & X0) << 7),
        3 => [m[7], 0, 0, 0, 0, 0, 0, 0],
        4 => [0, 0, 0, 0, 0, 0, 0, m[0]],
        _ => m.map(|w| w >> 56),
    }
}

/// The cells of brick `b` that touch those that `of` tells of each brick, and
/// those themselves.
pub(super) fn touching(b: IVec3, of: impl Fn(IVec3) -> Bits) -> Bits {
    WAYS.iter().enumerate().fold(grow(&of(b)), |all, (way, d)| or(&all, &spill(&of(b + d), BACK[way])))
}

/// `m` moved by a cell the way [`WAYS`]`[way]`, without what leaves the brick
/// (see [`spill`]).
#[inline]
fn shift(m: &Bits, way: usize) -> Bits {
    match way {
        0 => m.map(|w| w >> 8),
        1 => m.map(|w| (w & !X7) << 1),
        2 => m.map(|w| (w & !X0) >> 1),
        3 => std::array::from_fn(|z| if z > 0 { m[z - 1] } else { 0 }),
        4 => std::array::from_fn(|z| if z < 7 { m[z + 1] } else { 0 }),
        _ => m.map(|w| w << 8),
    }
}

/// The columns along `axis` that hold a cell of `m`.
pub(super) fn smear(m: &Bits, axis: usize) -> Bits {
    match axis {
        0 => m.map(|w| spread(rows(w)) * 0xFF),
        1 => m.map(|w| fold(w) * X0),
        _ => [m.iter().fold(0, |all, w| all | w); BRICK as usize],
    }
}

/// Eight bits, each the lowest one of a byte.
fn spread(bits: u64) -> u64 {
    (0..8).fold(0, |all, y| all | (bits >> y & 1) << (8 * y))
}

/// The cells at `at` along `axis`.
pub(super) fn plane(axis: usize, at: i32) -> Bits {
    match axis {
        0 => [X0 << at; BRICK as usize],
        1 => [0xFF << (8 * at); BRICK as usize],
        _ => std::array::from_fn(|z| if z as i32 == at { u64::MAX } else { 0 }),
    }
}

/// What `from` is joined to by cells of `within` in the brick, with no step
/// along `axis`.
pub(super) fn flood_across(from: &Bits, within: &Bits, axis: usize) -> Bits {
    let mut now = and(from, within);
    loop {
        let ways = (0..WAYS.len()).filter(|&way| WAYS[way][axis] == 0);
        let next = and(&ways.fold(now, |all, way| or(&all, &shift(&now, way))), within);
        if next == now {
            return now;
        }
        now = next;
    }
}

/// What `from` is joined to by cells of `within`, in the brick.
pub(crate) fn flood(from: &Bits, within: &Bits) -> Bits {
    let mut now = and(from, within);
    if *within == ALL && any(&now) {
        return ALL;
    }
    loop {
        // (along z in one go each way, so that a layer sees the one before)
        let mut next = now;
        for z in 0..8 {
            let beside = if z > 0 { next[z - 1] } else { 0 } | if z < 7 { next[z + 1] } else { 0 };
            let w = next[z] | beside & within[z];
            next[z] = w | ((w & !X7) << 1 | (w & !X0) >> 1 | w << 8 | w >> 8) & within[z];
        }
        if next == now {
            return now;
        }
        now = next;
    }
}

/// A set of cells. (A few thousand bricks stay in cache, where a hash set of
/// the same hundreds of thousands of cells does not.)
#[derive(Default, Clone)]
pub(crate) struct CellSet {
    bricks: FastMap<IVec3, Bits>,
    len: usize,
}

impl CellSet {
    /// The cells of these runs along +x.
    pub(crate) fn of_runs(runs: &[(IVec3, u32)]) -> Self {
        let mut set = Self::default();
        // (what follows is mostly in the same brick)
        let mut open: Option<(IVec3, Bits)> = None;
        for &(c, n) in runs {
            let row = (c.y & 7) << 3;
            let (mut x, end) = (c.x, c.x + n as i32);
            while x < end {
                let b = IVec3::new(x, c.y, c.z) >> 3;
                let len = (end - x).min(8 - (x & 7));
                if open.is_none_or(|o| o.0 != b) {
                    if let Some((at, m)) = open.replace((b, NONE)) {
                        set.add(at, &m);
                    }
                }
                let m = &mut open.as_mut().expect("just opened").1;
                m[(c.z & 7) as usize] |= (0xFFu64 >> (8 - len)) << (row + (x & 7));
                x += len;
            }
        }
        if let Some((at, m)) = open {
            set.add(at, &m);
        }
        set
    }

    /// Those in brick `b`.
    #[inline]
    pub(crate) fn of(&self, b: IVec3) -> Bits {
        self.bricks.get(&b).copied().unwrap_or(NONE)
    }

    /// Add `cells` of brick `b`.
    #[inline]
    pub(crate) fn add(&mut self, b: IVec3, cells: &Bits) {
        let m = self.bricks.entry(b).or_insert(NONE);
        self.len += count(&less(cells, m));
        *m = or(m, cells);
    }

    /// Take `cells` of brick `b` out of it.
    pub(super) fn take(&mut self, b: IVec3, cells: &Bits) {
        if let Some(m) = self.bricks.get_mut(&b) {
            self.len -= count(&and(cells, m));
            *m = less(m, cells);
        }
    }

    /// Add every cell of `other`.
    pub(crate) fn union(&mut self, other: &CellSet) {
        if self.len == 0 {
            self.clone_from(other);
            return;
        }
        for (&b, m) in &other.bricks {
            self.add(b, m);
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The cells it goes from and to, along each axis.
    pub(crate) fn span(&self) -> (IVec3, IVec3) {
        crate::bits::span_of(self.bricks.iter().map(|(&b, &m)| (b, m)))
    }

    /// The first of its cells, by z, then y, then x.
    pub(crate) fn start(&self) -> Option<IVec3> {
        crate::bits::start_of(self.bricks.iter().map(|(&b, &m)| (b, m)))
    }

    pub(super) fn clear(&mut self) {
        self.bricks.clear();
        self.len = 0;
    }

    /// Its bricks in their order: by z, then y, then x.
    pub(crate) fn sorted(&self) -> Vec<(IVec3, Bits)> {
        let mut out: Vec<_> = self.bricks.iter().filter(|b| any(b.1)).map(|(&b, &m)| (b, m)).collect();
        out.sort_by_cached_key(|(b, _)| (b.z, b.y, b.x));
        out
    }

    /// The cells next to these that are not among them, by the brick in the
    /// order of [`CellSet::sorted`].
    pub(super) fn rim(&self) -> Vec<(IVec3, Bits)> {
        // the cells round `at`, a brick of these with `own` in it or one
        // beside them
        let round = |at: IVec3, own: &Bits| less(&touching(at, |b| self.of(b)), own);
        let bricks: Vec<_> = self.bricks.iter().collect();
        let found = crate::crew::batches(&bricks, |some| {
            let mut out = vec![];
            for &(&b, own) in some {
                out.push((b, round(b, own)));
                for beside in WAYS.map(|d| b + d) {
                    // (the first of them that it is next to sees to it)
                    if !self.bricks.contains_key(&beside) && WAYS.iter().map(|d| beside + d).find(|n| self.bricks.contains_key(n)) == Some(b) {
                        out.push((beside, round(beside, &NONE)));
                    }
                }
            }
            out.retain(|(_, m)| any(m));
            out
        });
        let mut out = found.concat();
        out.sort_by_cached_key(|(b, _)| (b.z, b.y, b.x));
        out
    }

    /// The cells next to these, the way [`WAYS`]`[way]`, that are not among
    /// them.
    pub(super) fn beside(&self, way: usize) -> Self {
        let mut out = Self::default();
        for (&b, m) in &self.bricks {
            for (b, next) in [(b, shift(m, way)), (b + WAYS[way], spill(m, way))] {
                let next = less(&next, &self.of(b));
                if any(&next) {
                    out.add(b, &next);
                }
            }
        }
        out
    }

    /// Its cells with what they are of in `world`, brick by brick.
    pub(crate) fn cells(&self, world: &World) -> Vec<(IVec3, MaterialId)> {
        let mut out = Vec::with_capacity(self.len);
        for (b, m) in self.sorted() {
            let brick = world.brick(b).expect("loaded cells");
            out.extend(cells(m).map(|c| (b * BRICK + c, brick.get((c.x + 8 * c.y + 64 * c.z) as usize))));
        }
        out
    }
}

#[cfg(test)]
impl Land {
    /// Does the cell `c` stand by itself?
    fn stands(&mut self, world: &World, c: IVec3) -> bool {
        let (b, z, bit) = CellSet::at(c);
        self.look(world, b).stands[z] & bit != 0
    }
}

#[cfg(test)]
impl CellSet {
    fn at(c: IVec3) -> (IVec3, usize, u64) {
        (c >> 3, (c.z & 7) as usize, 1 << ((c.x & 7) | (c.y & 7) << 3))
    }

    pub(crate) fn contains(&self, c: &IVec3) -> bool {
        let (b, z, bit) = Self::at(*c);
        self.of(b)[z] & bit != 0
    }

    pub(crate) fn insert(&mut self, c: IVec3) {
        let (b, z, bit) = Self::at(c);
        let mut cells = NONE;
        cells[z] = bit;
        self.add(b, &cells);
    }
}

/// What a brick is of, as far as support goes.
#[derive(Clone, Copy)]
pub(super) struct Look {
    /// The cells that hold up what is on them, and those that only hang.
    pub carry: Bits,
    pub leaf: Bits,
    /// The cells that stand by themselves: carried by a straight column all
    /// the way down to the floor, or to land that is not loaded.
    pub stands: Bits,
}

/// (Land that is not loaded holds whatever touches it.)
const UNLOADED: Look = Look { carry: ALL, leaf: NONE, stands: ALL };

/// Everything at or under this brick's lowest layer is held.
const FLOOR: i32 = 0;

/// The land as far as a search has looked at it.
pub(super) struct Land {
    looks: FastMap<IVec3, Look>,
    /// The solid run of whole bricks last gone down in a brick column: its
    /// highest and lowest brick, and what of it stands.
    runs: FastMap<(i32, i32), (i32, i32, u64)>,
    /// The box of the cells looked at; empty at first.
    pub lo: IVec3,
    pub hi: IVec3,
}

impl Default for Land {
    fn default() -> Self {
        Self { looks: FastMap::default(), runs: FastMap::default(), lo: IVec3::MAX, hi: IVec3::MIN }
    }
}

impl Land {
    /// Cells `lo..=hi` were looked at.
    pub fn read(&mut self, lo: IVec3, hi: IVec3) {
        (self.lo, self.hi) = (self.lo.min(lo), self.hi.max(hi));
    }

    pub fn look(&mut self, world: &World, b: IVec3) -> Look {
        if let Some(l) = self.looks.get(&b) {
            return *l;
        }
        // down to where it is known what stands; `over`: the bricks on the
        // way that are not solid all through, from the top down
        let mut over: Vec<(IVec3, Bits, Bits)> = vec![];
        let mut at = b;
        let mut under = loop {
            if let Some(l) = self.looks.get(&at) {
                break top(&l.stands);
            }
            let brick = match world.brick(at) {
                None if at == b => {
                    self.read(b * BRICK, b * BRICK + (BRICK - 1));
                    self.looks.insert(b, UNLOADED);
                    return UNLOADED;
                }
                None => break u64::MAX,
                Some(Brick::Empty) if at != b => break 0,
                Some(brick) => brick,
            };
            if matches!(brick, Brick::Uniform(m) if at != b && carries(*m)) {
                let (lowest, stands) = self.run(world, at);
                at.y = lowest;
                break stands;
            }
            over.push((at, brick.bits_where(&carries), brick.bits_where(&is_foliage)));
            if at.y <= FLOOR {
                break u64::MAX;
            }
            at.y -= 1;
        };
        self.read(at * BRICK, b * BRICK + (BRICK - 1));
        while let Some((at, carry, leaf)) = over.pop() {
            let stands = if at.y < FLOOR { carry } else { standing(&carry, under) };
            under = top(&stands);
            self.looks.insert(at, Look { carry, leaf, stands });
        }
        self.looks[&b]
    }

    /// Down through whole solid bricks from `at`: the lowest one, and which
    /// columns of them stand.
    fn run(&mut self, world: &World, at: IVec3) -> (i32, u64) {
        let known = self.runs.get(&(at.x, at.z)).copied();
        let mut b = at;
        let stands = loop {
            if b.y <= FLOOR {
                break u64::MAX;
            }
            b.y -= 1;
            if let Some((_, lowest, stands)) = known.filter(|k| (k.1..=k.0).contains(&b.y)) {
                b.y = lowest;
                break stands;
            }
            match world.brick(b) {
                Some(Brick::Uniform(m)) if carries(*m) => {}
                _ => {
                    b.y += 1;
                    let stands = top(&self.look(world, b - IVec3::Y).stands);
                    break stands;
                }
            }
        };
        self.runs.insert((at.x, at.z), (at.y, b.y, stands));
        (b.y, stands)
    }
}

/// The highest layer of `m`, with bit x + 8 z.
fn top(m: &Bits) -> u64 {
    (0..8).fold(0, |t, z| t | m[z] >> 56 << (8 * z))
}

/// The cells of `carry` with nothing but such cells under them, down to the
/// columns `under` the brick that stand (bit x + 8 z).
fn standing(carry: &Bits, under: u64) -> Bits {
    std::array::from_fn(|z| {
        let mut w = carry[z] & (under >> (8 * z) & 0xFF);
        for _ in 0..7 {
            w |= w << 8 & carry[z];
        }
        w
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(rng: &mut crate::rng::Rng) -> Bits {
        std::array::from_fn(|_| rng.next_u64() | rng.next_u64())
    }

    fn bit(m: &Bits, c: IVec3) -> bool {
        c.cmpge(IVec3::ZERO).all() && c.cmplt(IVec3::splat(8)).all() && m[c.z as usize] >> (c.x + 8 * c.y) & 1 != 0
    }

    #[test]
    fn masks_grow_spill_and_flood_as_their_cells_do() {
        let mut rng = crate::rng::Rng::new(11);
        for _ in 0..50 {
            let m = random(&mut rng);
            let all = || cells(ALL);
            assert_eq!(cells(grow(&m)).collect::<Vec<_>>(), all().filter(|&c| WAYS.iter().any(|&d| bit(&m, c + d))).collect::<Vec<_>>());
            for (way, d) in WAYS.into_iter().enumerate() {
                let over: Vec<_> = all().filter(|&c| bit(&m, c + d * 8 - d)).collect();
                assert_eq!(cells(spill(&m, way)).collect::<Vec<_>>(), over, "{d}");
            }
            let Some(from) = first(&m) else { continue };
            let (mut seen, mut stack) = (from, cells(from).collect::<Vec<_>>());
            while let Some(c) = stack.pop() {
                for q in WAYS.map(|d| c + d) {
                    if bit(&m, q) && !bit(&seen, q) {
                        seen[q.z as usize] |= 1 << (q.x + 8 * q.y);
                        stack.push(q);
                    }
                }
            }
            assert_eq!(flood(&from, &m), seen);
        }
    }

    #[test]
    fn a_cell_stands_on_a_solid_column_down_to_the_floor() {
        use crate::material::ids::{LEAVES, STONE};
        let mut w = World::with_chunks(IVec3::new(1, 3, 1));
        w.fill_box(IVec3::ZERO, IVec3::new(32, 60, 32), STONE);
        let mut rng = crate::rng::Rng::new(5);
        for k in 0..600 {
            let c = IVec3::new(rng.range_i32(0, 32), rng.range_i32(-1, 90), rng.range_i32(0, 32)).max(IVec3::ZERO);
            w.set_raw(c, [crate::world::AIR, STONE, STONE, LEAVES][k % 4]);
        }
        for order in 0..2 {
            let mut land = Land::default();
            for k in 0..32 * 96 * 32 {
                let k = if order == 0 { k } else { 32 * 96 * 32 - 1 - k };
                let c = IVec3::new(k % 32, k / 32 % 96, k / 32 / 96);
                let stands = (0..=c.y).all(|y| carries(w.material(c.with_y(y))));
                assert_eq!(land.stands(&w, c), stands, "{c}");
            }
            assert!(land.stands(&w, IVec3::new(-1, 50, 3)), "land that is not loaded holds");
        }
    }

    #[test]
    fn a_rim_is_every_cell_beside_a_removal() {
        let mut rng = crate::rng::Rng::new(7);
        for (n, span) in [(400, IVec3::new(9, 7, 8)), (3000, IVec3::new(150, 6, 5)), (60, IVec3::splat(40)), (3, IVec3::splat(5000))] {
            let runs: Vec<(IVec3, u32)> = (0..n)
                .map(|_| (IVec3::new(rng.range_i32(-3, span.x), rng.range_i32(-5, span.y), rng.range_i32(-70, span.z - 70)), 1 + rng.next_u64() as u32 % 20))
                .collect();
            let gone: super::super::HashSet<IVec3> = runs.iter().flat_map(|r| (0..r.1 as i32).map(move |k| r.0 + IVec3::X * k)).collect();
            let set = CellSet::of_runs(&runs);
            assert_eq!(set.len(), gone.len());
            let rim: super::super::HashSet<IVec3> = gone.iter().flat_map(|&c| WAYS.map(|d| c + d)).filter(|c| !gone.contains(c)).collect();
            let by_brick = set.rim();
            assert!(by_brick.windows(2).all(|w| (w[0].0.z, w[0].0.y, w[0].0.x) < (w[1].0.z, w[1].0.y, w[1].0.x)), "each brick once, in order");
            let mut got = CellSet::default();
            by_brick.iter().for_each(|(b, m)| got.add(*b, m));
            assert_eq!(got.len(), rim.len());
            assert!(rim.iter().all(|c| got.contains(c)));
        }
    }
}
