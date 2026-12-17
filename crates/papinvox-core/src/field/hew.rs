//! Axe work. Each blow takes a wedge out of the weakest section in reach.
//! Once too little wood is left to carry the piece, the rest tears along
//! its fibres and leaves splinters on both sides instead of a flat cut.
use super::*;
use std::cell::{Cell, RefCell};

/// Wood left standing, in percent of the sound section, that still holds.
const HINGE: usize = 9;

/// A brick's cells: a word per z layer, bit x + 8y.
pub(crate) type Bits = [u64; 8];

// Planes to compare, up and down the grain.
fn levels(step: i32) -> impl Iterator<Item = i32> {
    let r = crate::res();
    (-3 * r..=3 * r).step_by(step as usize)
}

/// The wood round a blow as one bit per cell, and the cells taken out of it.
/// A blow asks for the same cells dozens of times: a brick is read once,
/// when its first cell is asked for, and turned so that the grain runs along
/// its bytes. Places are (a, b) across the grain and c along it, from the
/// aimed cell. A slanted cut shears the planes: the plane `c` lies at
/// `c + lift(a, b)` along the grain.
struct Timber<F: Fn(IVec3) -> Bits> {
    read: F,
    /// Grain direction and the two axes across it.
    axes: [usize; 3],
    at: IVec3,
    /// Rise of the planes per cell across, in 64ths, along a and b.
    slope: [i32; 2],
    /// Lowest brick of the box covered and its size in bricks, as (c, a, b).
    lo: [i32; 3],
    dims: [i32; 3],
    /// Per brick of the box: its place in `bricks` + 1, 0 = not read yet.
    slots: Vec<Cell<u32>>,
    /// Wood and removed cells: a word per b, bit c + 8a.
    bricks: RefCell<Vec<[Bits; 2]>>,
}

impl<F: Fn(IVec3) -> Bits> Timber<F> {
    /// `across` and `along`: how far from `at` cells are looked at.
    fn new(read: F, axes: [usize; 3], at: IVec3, across: i32, along: i32, slope: [i32; 2]) -> Self {
        let rise = ((slope[0].abs() + slope[1].abs()) * across + 63) / 64;
        let span = [along + rise, across, across];
        let lo = [0, 1, 2].map(|i| (at[axes[i]] - span[i]) >> 3);
        let dims = [0, 1, 2].map(|i| ((at[axes[i]] + span[i]) >> 3) - lo[i] + 1);
        Self { read, axes, at, slope, lo, dims, slots: vec![Cell::new(0); dims.iter().product::<i32>() as usize], bricks: RefCell::default() }
    }

    /// How far along the grain the planes lie at (a, b).
    fn lift(&self, a: i32, b: i32) -> i32 {
        (a * self.slope[0] + b * self.slope[1] + 32) >> 6
    }

    fn cell(&self, a: i32, b: i32, c: i32) -> IVec3 {
        let mut p = self.at;
        p[self.axes[0]] += c + self.lift(a, b);
        p[self.axes[1]] += a;
        p[self.axes[2]] += b;
        p
    }

    /// Place in `bricks` of a brick of the box, given as (c, a, b).
    fn brick(&self, q: [i32; 3]) -> usize {
        let [c, a, b] = [0, 1, 2].map(|i| q[i] - self.lo[i]);
        let slot = &self.slots[((b * self.dims[1] + a) * self.dims[0] + c) as usize];
        if slot.get() == 0 {
            let mut o = IVec3::ZERO;
            for i in 0..3 {
                o[self.axes[i]] = q[i];
            }
            let cells = (self.read)(o);
            let mut turned = [0; 8];
            if cells == [u64::MAX; 8] {
                turned = cells;
            } else {
                for (z, word) in cells.into_iter().enumerate() {
                    let mut left = word;
                    while left != 0 {
                        let i = left.trailing_zeros() as usize;
                        left &= left - 1;
                        let p = [i & 7, i >> 3, z];
                        turned[p[self.axes[2]]] |= 1 << (p[self.axes[0]] + 8 * p[self.axes[1]]);
                    }
                }
            }
            let mut bricks = self.bricks.borrow_mut();
            bricks.push([turned, [0; 8]]);
            slot.set(bricks.len() as u32);
        }
        slot.get() as usize - 1
    }

    /// Brick, word and bit of a cell. Every cell a blow looks at lies in the box.
    fn locate(&self, a: i32, b: i32, c: i32) -> (usize, usize, i32) {
        let c = c + self.lift(a, b);
        let (a, b, c) = (a + self.at[self.axes[1]], b + self.at[self.axes[2]], c + self.at[self.axes[0]]);
        (self.brick([c >> 3, a >> 3, b >> 3]), (b & 7) as usize, (c & 7) + 8 * (a & 7))
    }

    fn solid(&self, a: i32, b: i32, c: i32) -> bool {
        let (i, word, bit) = self.locate(a, b, c);
        self.bricks.borrow()[i][0][word] >> bit & 1 != 0
    }

    /// No wood, or taken by this blow.
    fn open(&self, a: i32, b: i32, c: i32) -> bool {
        let (i, word, bit) = self.locate(a, b, c);
        let [wood, gone] = &self.bricks.borrow()[i];
        (wood[word] & !gone[word]) >> bit & 1 == 0
    }

    fn take(&self, a: i32, b: i32, c: i32) {
        let (i, word, bit) = self.locate(a, b, c);
        self.bricks.borrow_mut()[i][1][word] |= 1 << bit;
    }

    /// Wood of the plane at `c` in one 8 x 8 tile (its brick across the
    /// grain): bit (a & 7) + 8 (b & 7).
    fn tile(&self, ta: i32, tb: i32, c: i32) -> u64 {
        if self.slope != [0, 0] {
            let (a, b) = (ta * 8 - self.at[self.axes[1]], tb * 8 - self.at[self.axes[2]]);
            return (0..64).filter(|i| self.solid(a + (i & 7), b + (i >> 3), c)).fold(0, |m, i| m | 1 << i);
        }
        let c = c + self.at[self.axes[0]];
        let i = self.brick([c >> 3, ta, tb]);
        let wood = &self.bricks.borrow()[i][0];
        // the product gathers one bit of each byte in the top byte
        let row = |w: u64| (w >> (c & 7) & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        wood.iter().enumerate().fold(0, |m, (b, &w)| m | row(w) << (8 * b))
    }
}

// One transverse plane of the piece, sampled around the line of the blow.
struct Section {
    /// Where the blow meets it (a, b).
    entry: (i32, i32),
    /// Connected wood, a word per tile of the frame.
    wood: Vec<u64>,
    count: usize,
}

struct Frame<F: Fn(IVec3) -> Bits> {
    timber: Timber<F>,
    reach: i32,
    /// Lowest tile within reach and tiles per axis (a, b).
    lo: [i32; 2],
    tiles: [i32; 2],
}

impl<F: Fn(IVec3) -> Bits> Frame<F> {
    fn new(timber: Timber<F>, reach: i32) -> Self {
        let at = [timber.at[timber.axes[1]], timber.at[timber.axes[2]]];
        let lo = at.map(|v| (v - reach) >> 3);
        let tiles = [0, 1].map(|i| ((at[i] + reach) >> 3) - lo[i] + 1);
        Self { timber, reach, lo, tiles }
    }

    fn slot(&self, a: i32, b: i32) -> Option<usize> {
        let side = 2 * self.reach + 1;
        let (a, b) = (a + self.reach, b + self.reach);
        ((0..side).contains(&a) && (0..side).contains(&b)).then(|| (b * side + a) as usize)
    }

    /// Tile and bit of a place within reach.
    fn place(&self, a: i32, b: i32) -> (usize, i32) {
        let t = &self.timber;
        let (a, b) = (a + t.at[t.axes[1]], b + t.at[t.axes[2]]);
        ((((b >> 3) - self.lo[1]) * self.tiles[0] + (a >> 3) - self.lo[0]) as usize, (a & 7) + 8 * (b & 7))
    }

    /// The (a, b) of the first cell of tile `i`.
    fn corner(&self, i: usize) -> (i32, i32) {
        let t = &self.timber;
        let i = i as i32;
        ((i % self.tiles[0] + self.lo[0]) * 8 - t.at[t.axes[1]], (i / self.tiles[0] + self.lo[1]) * 8 - t.at[t.axes[2]])
    }

    fn cells<'a>(&'a self, wood: &'a [u64]) -> impl Iterator<Item = (i32, i32)> + 'a {
        wood.iter().enumerate().filter(|w| *w.1 != 0).flat_map(|(i, &word)| {
            let (a, b) = self.corner(i);
            (0..64).filter(move |bit| word >> bit & 1 != 0).map(move |bit| (a + (bit & 7), b + (bit >> 3)))
        })
    }

    /// Wood of the plane `along` in tile `i`.
    fn tile(&self, i: usize, along: i32) -> u64 {
        let i = i as i32;
        self.timber.tile(i % self.tiles[0] + self.lo[0], i / self.tiles[0] + self.lo[1], along)
    }

    /// Places of tile `i` within reach.
    fn disc(&self, i: usize) -> u64 {
        let (a, b) = self.corner(i);
        let r2 = self.reach * self.reach;
        let (fa, fb) = (a.abs().max((a + 7).abs()), b.abs().max((b + 7).abs()));
        if fa * fa + fb * fb <= r2 {
            return u64::MAX;
        }
        (0..64).filter(|bit| (a + (bit & 7)).pow(2) + (b + (bit >> 3)).pow(2) <= r2).fold(0, |m, bit| m | 1 << bit)
    }

    /// Where the blow meets the wood of the plane `along` cells up the grain.
    fn entry(&self, dir: IVec3, along: i32) -> Option<(i32, i32)> {
        let [_, ka, kb] = self.timber.axes;
        let (da, db) = (dir[ka], dir[kb]);
        let solid = |(a, b): (i32, i32)| self.timber.solid(a, b, along);
        let long = da.abs().max(db.abs());
        if long == 0 {
            return solid((0, 0)).then_some((0, 0));
        }
        let step = |t: i32| ((2 * da * t + long).div_euclid(2 * long), (2 * db * t + long).div_euclid(2 * long));
        let far = 8 * crate::res();
        if solid((0, 0)) {
            let back = (1..=far).find(|&t| !solid(step(-t))).unwrap_or(1);
            Some(step(1 - back))
        } else {
            (1..=far).map(step).find(|&p| solid(p))
        }
    }

    /// The wood connected to the entry, flooded a tile at a time.
    fn section(&self, dir: IVec3, along: i32) -> Option<Section> {
        const A0: u64 = 0x0101_0101_0101_0101;
        const A7: u64 = A0 << 7;
        let entry = self.entry(dir, along)?;
        self.slot(entry.0, entry.1)?;
        let n = (self.tiles[0] * self.tiles[1]) as usize;
        let mut wood = vec![0; n];
        let mut within = vec![None; n];
        let (first, bit) = self.place(entry.0, entry.1);
        within[first] = Some(self.tile(first, along) & self.disc(first) | 1 << bit);
        let mut open = vec![(first, 1_u64 << bit)];
        while let Some((i, seed)) = open.pop() {
            let fits = *within[i].get_or_insert_with(|| self.tile(i, along) & self.disc(i));
            let mut m = wood[i] | seed & fits;
            if m == wood[i] {
                continue;
            }
            loop {
                let grown = (m | m << 8 | m >> 8 | (m & !A7) << 1 | (m & !A0) >> 1) & fits;
                if grown == m {
                    break;
                }
                m = grown;
            }
            wood[i] = m;
            let (ta, tb, w) = (i as i32 % self.tiles[0], i as i32 / self.tiles[0], self.tiles[0] as usize);
            for (inside, to, seed) in [
                (ta > 0, i.wrapping_sub(1), (m & A0) << 7),
                (ta + 1 < self.tiles[0], i + 1, (m & A7) >> 7),
                (tb > 0, i.wrapping_sub(w), m << 56),
                (tb + 1 < self.tiles[1], i + w, m >> 56),
            ] {
                if inside && seed & !wood[to] != 0 {
                    open.push((to, seed));
                }
            }
        }
        let count = wood.iter().map(|w| w.count_ones() as usize).sum();
        Some(Section { entry, wood, count })
    }

    /// The places of a section in the order a walk from its entry meets them.
    fn walk(&self, s: &Section) -> Vec<u32> {
        let side = (2 * self.reach + 1) as usize;
        let mut order = vec![u32::MAX; side * side];
        let mut cells = vec![s.entry];
        order[self.slot(s.entry.0, s.entry.1).unwrap()] = 0;
        let mut read = 0;
        while let Some(&(a, b)) = cells.get(read) {
            read += 1;
            for (a, b) in [(a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)] {
                let Some(i) = self.slot(a, b) else { continue };
                let (t, bit) = self.place(a, b);
                if order[i] == u32::MAX && s.wood[t] >> bit & 1 != 0 {
                    order[i] = cells.len() as u32;
                    cells.push((a, b));
                }
            }
        }
        order
    }

    /// A notch can part a section into islands, and the blow meets one of
    /// them or passes between. Everything that stands within the outline of
    /// the soundest section still carries the piece, so count it as well.
    /// The planes here are close enough to meet the notch of the blow
    /// before, even when the player looks down at it.
    fn complete(&self, dir: IVec3, sections: &mut Vec<(i32, Section)>) {
        let Some((_, best)) = sections.iter().max_by_key(|s| s.1.count) else { return };
        let outline = Section { entry: best.entry, wood: best.wood.clone(), count: best.count };
        let order = std::cell::OnceCell::new();
        let [_, ka, kb] = self.timber.axes;
        for along in levels((crate::res() / 4).max(1)) {
            let known = sections.iter().position(|s| s.0 == along);
            let mut more = vec![0; outline.wood.len()];
            for (i, &o) in outline.wood.iter().enumerate().filter(|w| *w.1 != 0) {
                more[i] = o & self.tile(i, along) & !known.map_or(0, |j| sections[j].1.wood[i]);
            }
            let count: usize = more.iter().map(|w| w.count_ones() as usize).sum();
            if let Some(j) = known {
                let s = &mut sections[j].1;
                s.wood.iter_mut().zip(more).for_each(|(w, m)| *w |= m);
                s.count += count;
            } else {
                // The island nearest to the line of the blow, front first.
                let key = |(a, b): (i32, i32)| dir[ka] * a + dir[kb] * b + 2 * (dir[kb] * a - dir[ka] * b).abs();
                let Some(least) = self.cells(&more).map(key).min() else { continue };
                let mut nearest: Vec<(i32, i32)> = self.cells(&more).filter(|&p| key(p) == least).collect();
                if nearest.len() > 1 {
                    let order = order.get_or_init(|| self.walk(&outline));
                    nearest.sort_unstable_by_key(|&(a, b)| self.slot(a, b).map(|i| order[i]));
                }
                sections.push((along, Section { entry: nearest[0], wood: more, count }));
            }
        }
    }
}

// A ray along the trunk can meet end grain. Never discard that axis.
// Sample neighbouring chords in the piece's own coordinates so a notch
// or a ridge of bark cannot decide the grain on its own.
fn grain_axis(solid: impl Fn(IVec3) -> bool, at: IVec3) -> usize {
    let r = crate::res();
    let limit = FELL_DM * r;
    (0..3)
        .max_by_key(|&k| {
            let chord = |p: IVec3| {
                if !solid(p) {
                    return 0;
                }
                let run = |s: i32| (1..limit).take_while(|&t| solid(p + IVec3::AXES[k] * (s * t))).count();
                1 + run(1) + run(-1)
            };
            let mut spans = [0; 9];
            spans[0] = chord(at);
            for (i, offset) in [-r, r, -2 * r, 2 * r].into_iter().enumerate() {
                for j in 1..=2 {
                    spans[2 * i + j] = chord(at + IVec3::AXES[(k + j) % 3] * offset);
                }
            }
            // The last continuous fibre at a nearly severed section
            // can be the only chord crossing the gap.
            let centre = spans[0];
            spans.sort_unstable();
            (centre + spans[6..].iter().sum::<usize>(), k == 1)
        })
        .unwrap_or(1)
}

/// Cells of a brick for which `wood` holds (x + 8y + 64z).
pub(crate) fn bits_of(cells: &[MaterialId; 512], wood: &dyn Fn(MaterialId) -> bool) -> Bits {
    let (mut last, mut is) = (cells[0], wood(cells[0]));
    std::array::from_fn(|z| {
        cells[64 * z..64 * (z + 1)].iter().enumerate().fold(0, |word, (i, &m)| {
            if m != last {
                (last, is) = (m, wood(m));
            }
            word | u64::from(is) << i
        })
    })
}

/// Cells taken out by one blow of size `bite` at `at`, travelling along
/// `dir`. `solid` tells the wood of the piece, `bits` the same for a whole
/// brick (by its coordinate). A break opens by `gap` cells. The second value tells whether the piece broke there.
pub(crate) fn blow(
    solid: &impl Fn(IVec3) -> bool,
    bits: impl Fn(IVec3) -> Bits,
    at: IVec3,
    dir: IVec3,
    edge: IVec3,
    bite: i32,
    gap: i32,
) -> (Vec<IVec3>, Option<(usize, i32)>) {
    if dir == IVec3::ZERO || dir.abs().max_element() > 1024 || !solid(at) {
        return (vec![], None);
    }
    let r = crate::res();
    // A blade held at an angle cuts in the plane of its swing and its edge;
    // otherwise across the grain. The planes run across the axis nearest to
    // their normal and rise along the other two (by one cell a cell at most).
    let normal = dir.as_vec3().cross(edge.as_vec3());
    let held = normal.abs().max_element() > 0.1 * dir.as_vec3().length() * edge.as_vec3().length();
    let k = if held {
        let n = normal.abs();
        (0..3).max_by(|&a, &b| n[a].total_cmp(&n[b]).then(b.cmp(&a))).unwrap_or(1)
    } else {
        grain_axis(solid, at)
    };
    let slope = if held {
        // nearly level is level: a few degrees off would only fray the cut
        [(k + 1) % 3, (k + 2) % 3].map(|j| (-normal[j] / normal[k] * 64.0).round() as i32).map(|s| if s.abs() < 6 { 0 } else { s.clamp(-64, 64) })
    } else {
        [0, 0]
    };
    // End-on hits have no projected direction. Give the wedge a
    // deterministic transverse direction instead of zero pressure.
    let dir = if dir[(k + 1) % 3] == 0 && dir[(k + 2) % 3] == 0 { IVec3::AXES[(k + 1) % 3] } else { dir };
    // A blow cuts the trunk or branch it meets, not every limb that joins
    // it in the same plane: reach no further than that piece is thick
    // where the blade goes in.
    let reach = {
        let (ka, kb) = ((k + 1) % 3, (k + 2) % 3);
        let (da, db) = (dir[ka], dir[kb]);
        let long = da.abs().max(db.abs()).max(1);
        let step = |from: IVec3, t: i32| {
            let mut p = from;
            p[ka] += (2 * da * t + long).div_euclid(2 * long);
            p[kb] += (2 * db * t + long).div_euclid(2 * long);
            p
        };
        let limit = FELL_DM * r;
        // Measured on sound wood above and below the notch as well, so the
        // reach does not shrink as the notch deepens.
        let chord = |c: i32| {
            let mut from = at;
            from[k] += c;
            let first = (0..=4 * r).find(|&t| solid(step(from, t)))?;
            let from = step(from, first);
            let run = |s: i32| (1..limit).take_while(|&t| solid(step(from, s * t))).count() as i32;
            Some(1 + run(1) + run(-1))
        };
        let away = bite + 3 * r;
        let thick = [0, away, -away].into_iter().filter_map(chord).max().unwrap_or(0);
        (2 * thick + 2 * r).clamp(3 * r, limit)
    };
    // Across the grain the wedge spreads 4 bites from a point of the
    // section; along it, the planes lie 3 dm away at most and the wedge,
    // the chips and the tear a bite or under 6 dm from theirs.
    let timber = Timber::new(bits, [k, (k + 1) % 3, (k + 2) % 3], at, reach + 4 * bite + 2, 3 * r + bite.max(6 * r) + gap + 2, slope);
    let frame = Frame::new(timber, reach);
    let side = (2 * reach + 1) as usize;
    let mut sections: Vec<(i32, Section)> = levels(r).filter_map(|along| frame.section(dir, along).map(|s| (along, s))).collect();
    frame.complete(dir, &mut sections);
    // The middle one: spreading roots or a fork would make any trunk above
    // them look thin, and a notch makes its own section small.
    let mut sizes: Vec<usize> = sections.iter().map(|s| s.1.count).collect();
    sizes.sort_unstable();
    let sound = sizes.get(sizes.len() / 2).copied().unwrap_or(0);
    // Follow a notch that is already there rather than start beside it.
    let Some((along, cut)) = sections.iter().min_by_key(|(o, s)| s.count + sound * o.unsigned_abs() as usize / (12 * r) as usize) else {
        return (vec![], None);
    };
    let along = *along;
    let [_, ka, kb] = frame.timber.axes;
    let (ea, eb) = cut.entry;
    let cut: Vec<(i32, i32)> = frame.cells(&cut.wood).collect();
    let (da, db) = (dir[ka] as f32, dir[kb] as f32);
    let len = (da * da + db * db).sqrt();
    let (da, db) = if len > 0. { (da / len, db / len) } else { (0., 0.) };
    let (ga, gb) = (at[ka], at[kb]);
    // Bundles of fibre chip off unevenly. Keyed to world or body cells, so
    // the next blow meets the same grain.
    let fibre = |a: i32, b: i32, span: i32| grain(5 * (ga + a) + 2 * (gb + b), 5 * (gb + b) - 2 * (ga + a), (5 * span).max(2)) as f32 / 128.;
    let known = vec![Cell::new(f32::NAN); side * side];
    let pressure = |a: i32, b: i32| {
        let memo = frame.slot(a, b).map(|i| &known[i]);
        if let Some(v) = memo.map(Cell::get).filter(|v| !v.is_nan()) {
            return v;
        }
        let (x, y) = ((a - ea) as f32, (b - eb) as f32);
        let across = x * db - y * da;
        let deep = x * da + y * db;
        // A blade is wider than the cut is deep.
        let v = (deep * deep + across * across * 0.07).sqrt() * (1. + 0.24 * fibre(a, b, r / 2) + 0.15 * fibre(a, b, r * 3 / 2));
        if let Some(m) = memo {
            m.set(v);
        }
        v
    };
    let mut depths: Vec<f32> = cut.iter().map(|&(a, b)| pressure(a, b)).collect();
    let share = (sound * (40 * bite / (10 * r)).clamp(4, 40) as usize / 100).max((r * r) as usize);
    let rank = share.min(depths.len()) - 1;
    let depth = (*depths.select_nth_unstable_by(rank, f32::total_cmp).1).clamp(0.5, bite as f32);
    // The lower cheek of the notch is flat, the upper one slopes.
    let high = bite;
    let inside = |a: i32, b: i32, c: i32| {
        // the slope only takes away from what the pressure leaves
        let flat = pressure(a, b);
        if c == 0 || flat > depth {
            return flat <= depth;
        }
        let rough = 1. + 0.22 * grain(3 * c + 7 * (ga + a), 3 * c + 7 * (gb + b), (4 * r).max(3)) as f32 / 128.;
        flat + c.abs() as f32 * if c > 0 { 1.05 } else { 2.1 } * rough <= depth
    };
    let mut gone = vec![];
    let mut take = |a: i32, b: i32, c: i32| {
        frame.timber.take(a, b, c);
        gone.push(frame.timber.cell(a, b, c));
    };
    // The blade spans a hole that is already there, to both sides of it.
    let mut open: Vec<(i32, i32, i32)> = cut.iter().filter(|&&(a, b)| inside(a, b, 0)).map(|&(a, b)| (a, b, 0)).collect();
    while let Some((a, b, c)) = open.pop() {
        if c.abs() > high || (a - ea).abs().max((b - eb).abs()) > 4 * bite || frame.timber.open(a, b, along + c) || !inside(a, b, c) {
            continue;
        }
        take(a, b, along + c);
        open.extend([(a - 1, b, c), (a + 1, b, c), (a, b - 1, c), (a, b + 1, c), (a, b, c - 1), (a, b, c + 1)]);
    }
    // Chips fly off the cheeks as well, so the mouth of the notch opens a
    // little further with every blow: a wedge whose tip is the deepest cut.
    let ahead = |a: i32, b: i32| a as f32 * da + b as f32 * db;
    let mut columns = vec![0_u64; (frame.tiles[0] * frame.tiles[1]) as usize];
    for (_, s) in &sections {
        columns.iter_mut().zip(&s.wood).for_each(|(c, w)| *c |= w);
    }
    let columns: Vec<(i32, i32)> = frame.cells(&columns).collect();
    let fresh = cut.iter().filter(|&&(a, b)| frame.timber.open(a, b, along));
    let tip = fresh.map(|&(a, b)| ahead(a, b)).fold(f32::MIN, f32::max);
    let mut chips = vec![];
    for &(a, b) in &columns {
        let side = ((a - ea) as f32 * db - (b - eb) as f32 * da).abs();
        let back = (tip - ahead(a, b)) * (1. + 0.35 * fibre(a, b, r / 2) + 0.2 * fibre(a, b, r));
        // The mouth narrows towards its corners, like an eye.
        let back = back * (1. - (side / (4. * depth)).powi(2));
        if back <= 0. || !frame.timber.open(a, b, along) {
            continue;
        }
        for (way, most) in [(1, (0.62 * back).min(2.4 * r as f32)), (-1, (0.45 * back).min(1.7 * r as f32))] {
            let Some(skin) = (1..=most as i32).find(|&c| !frame.timber.open(a, b, along + way * c)) else { continue };
            let flake = skin + (r / 2).max(1);
            chips.extend((skin..=(most as i32).min(flake)).map(|c| (a, b, along + way * c)).filter(|&(a, b, c)| frame.timber.solid(a, b, c)));
        }
    }
    for (a, b, c) in chips {
        take(a, b, c);
    }
    let left = cut.iter().filter(|&&(a, b)| !frame.timber.open(a, b, along)).count();
    if left * 100 > sound * HINGE {
        return (gone, None);
    }
    // Height of the tear over every column of the piece. Lower wood stays
    // below `lo`, upper wood above `hi`. Sides that are already open keep
    // their gap. Raise `hi` next to a splinter so that none of it bridges.
    const NONE: (i32, i32) = (i32::MAX, i32::MIN);
    let mut tear = vec![NONE; side * side];
    let reach = 4 * r;
    for &(a, b) in &columns {
        let Some(i) = frame.slot(a, b) else { continue };
        let open = |c: i32| frame.timber.open(a, b, along + c);
        tear[i] = if open(0) {
            let lo = (1..=reach).find(|&c| !open(-c)).map_or(-reach, |c| 1 - c);
            let hi = (1..=reach).find(|&c| !open(c)).map_or(reach, |c| c - 1);
            (lo, hi)
        } else {
            let h = (0.35 + 1.25 * fibre(a, b, r) + 0.95 * fibre(a, b, (r / 3).max(1))) * r as f32;
            let lo = h.round() as i32;
            (lo, lo + gap.max(1) - 1)
        };
    }
    for &(a, b) in &columns {
        let Some(i) = frame.slot(a, b) else { continue };
        let (lo, mut hi) = tear[i];
        for (a2, b2) in [(a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)] {
            if let Some((z, _)) = frame.slot(a2, b2).map(|j| tear[j]).filter(|t| *t != NONE) {
                // the neighbour's plane may lie a cell higher or lower
                let t = &frame.timber;
                hi = hi.max(z - 1 + t.lift(a2, b2) - t.lift(a, b));
            }
        }
        for c in lo..=hi {
            if !frame.timber.open(a, b, along + c) {
                take(a, b, along + c);
            }
        }
    }
    (gone, Some((k, at[k] + along)))
}

/// Round wood that the cut lays bare. It shows pale under the dark bark.
pub(crate) fn skin(gone: &[IVec3], get: &impl Fn(IVec3) -> MaterialId) -> Vec<IVec3> {
    // one bit per cell of the cut's box: cut, or looked at already
    let Some(lo) = gone.iter().copied().reduce(IVec3::min).map(|p| p - 1) else { return vec![] };
    let dims = (gone.iter().copied().fold(lo, IVec3::max) - lo + 2).as_usizevec3();
    let mut done = vec![0_u64; (dims.x * dims.y * dims.z).div_ceil(64)];
    let mut mark = |p: IVec3| {
        let q = (p - lo).as_usizevec3();
        let i = (q.z * dims.y + q.y) * dims.x + q.x;
        let was = done[i >> 6] >> (i & 63) & 1 != 0;
        done[i >> 6] |= 1 << (i & 63);
        !was
    };
    for &p in gone {
        mark(p);
    }
    let mut bare: Vec<IVec3> =
        gone.iter().flat_map(|&p| FACES.map(|d| p + d)).filter(|&p| mark(p) && matches!(get(p), LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE)).collect();
    bare.sort_unstable_by_key(|p| (p.z, p.y, p.x));
    bare
}

/// One blow at standing timber, and the axis of the trunk when it gave way. Planks next to a trunk are another piece.
pub(super) fn standing(world: &World, at: IVec3, dir: IVec3, edge: IVec3, bite: i32) -> (Writes, Option<usize>) {
    let start = world.material(at);
    if !timber(start) {
        return (vec![], None);
    }
    let last = std::cell::Cell::new((IVec3::MAX, None));
    let get = |p: IVec3| {
        let (c, l) = split_cell(p);
        if last.get().0 != c {
            last.set((c, world.chunk(c)));
        }
        last.get().1.map_or(AIR, |ch: &Chunk| ch.get(l))
    };
    let wood = |m| timber(m) && (m == PLANKS) == (start == PLANKS);
    let bits = |b: IVec3| world.brick(b).map_or([0; 8], |b| b.bits_where(&wood));
    let (gone, broke) = blow(&|p| wood(get(p)), bits, at, dir, edge, bite, crate::res() / 2);
    let bare = skin(&gone, &get);
    (gone.into_iter().map(|p| (p, AIR)).chain(bare.into_iter().map(|p| (p, HEARTWOOD))).collect(), broke.map(|b| b.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::VoxelBody;
    use crate::sim::{parse_replay, write_replay, Command, Sim};
    use glam::{Quat, Vec3};

    fn trunk(radius: i32) -> World {
        let mut w = World::with_chunks(IVec3::new(3, 3, 3));
        w.fill_box(IVec3::ZERO, IVec3::new(96, 10, 96), DIRT);
        for z in -radius..=radius {
            for x in -radius..=radius {
                if x * x + z * z <= radius * radius {
                    let p = IVec3::new(48 + x, 10, 48 + z);
                    w.fill_box(p, p.with_y(60) + IVec3::new(1, 0, 1), LOG);
                }
            }
        }
        w
    }

    // Swing at the first wood on a fixed line until the trunk comes loose.
    fn fell(sim: &mut Sim, y: i32, bite: i32) -> usize {
        for n in 1..60_u64 {
            // The blade also catches what stands beside the line.
            let near = [0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8].into_iter().flat_map(|z| (20..80).map(move |x| IVec3::new(x, y, 48 + z)));
            let Some(at) = near.into_iter().find(|&p| matches!(sim.world.material(p), LOG | HEARTWOOD)) else { return n as usize - 1 };
            sim.submit(Command::Stroke { op_id: n, at, radius: bite, mode: Stroke::Hew { dir: IVec3::new(60, -14, 9), edge: IVec3::ZERO } });
            for _ in 0..12 {
                sim.step();
            }
            if !sim.bodies.is_empty() {
                return n as usize;
            }
        }
        panic!("the trunk never fell");
    }

    #[test]
    fn several_blows_fell_a_trunk_and_a_thick_one_takes_more() {
        let mut counts = vec![];
        for radius in [2, 4, 8] {
            let mut sim = Sim::new(trunk(radius));
            let total = sim.world.material_counts()[&LOG];
            counts.push(fell(&mut sim, 22, 3));
            let b = &sim.bodies[0];
            assert!(b.solid as u64 > total / 2, "the upper trunk must fall whole");
            assert!(timber(sim.world.material(IVec3::new(48, 14, 48))), "the stump stays");
        }
        assert!((4..=12).contains(&counts[0]), "{counts:?}");
        assert!(counts[2] > counts[0], "{counts:?}");
        let mut sim = Sim::new(trunk(4));
        assert!(fell(&mut sim, 22, 5) < counts[1].max(3));
    }

    // The blow reads whole bricks turned along the grain: each place must be
    // the cell `cell` names, on every axis and below zero too.
    #[test]
    fn turned_bricks_hold_the_same_wood() {
        let solid = |p: IVec3| crate::rng::hash2(p.x as u32, p.y, p.z) > u32::MAX / 3;
        let bits = |b: IVec3| std::array::from_fn(|z| (0..64).filter(|i| solid(b * 8 + IVec3::new(i & 7, i >> 3, z as i32))).fold(0, |w, i| w | 1 << i));
        for k in 0..3 {
            let t = Timber::new(bits, [k, (k + 1) % 3, (k + 2) % 3], IVec3::new(-5, 3, 14), 19, 11, [0, 0]);
            for (a, b, c) in (-19..=19).flat_map(|a| (-19..=19).flat_map(move |b| (-11..=11).map(move |c| (a, b, c)))) {
                assert_eq!(t.solid(a, b, c), solid(t.cell(a, b, c)), "axis {k}: {a} {b} {c}");
                assert_eq!(t.open(a, b, c), !t.solid(a, b, c));
                let [_, ka, kb] = t.axes;
                let (wa, wb) = (a + t.at[ka], b + t.at[kb]);
                assert_eq!(t.tile(wa >> 3, wb >> 3, c) >> ((wa & 7) + 8 * (wb & 7)) & 1 != 0, t.solid(a, b, c));
            }
            t.take(1, -2, 3);
            assert!(t.open(1, -2, 3));
        }
    }

    #[test]
    fn grain_survives_a_notch_on_each_local_axis() {
        for k in 0..3 {
            let solid = |p: IVec3| {
                let a = p[(k + 1) % 3];
                let b = p[(k + 2) % 3];
                p[k].abs() < 40 && a.abs() <= 5 && b.abs() <= 5 && !(p[k] == 1 && a >= 4)
            };
            assert_eq!(grain_axis(solid, IVec3::AXES[(k + 1) % 3] * 5), k);
        }
    }

    #[test]
    fn steep_and_end_on_views_keep_the_same_transverse_cut() {
        let w = trunk(7);
        let wood = |m| timber(m);
        for dir in [IVec3::Z, IVec3::new(0, -63, 1), -IVec3::Y] {
            let bits = |b: IVec3| w.brick(b).map_or([0; 8], |b| b.bits_where(&wood));
            let (gone, _) = blow(&|p| wood(w.material(p)), bits, IVec3::new(48, 30, 41), dir, IVec3::ZERO, 3, 1);
            assert!(!gone.is_empty());
            assert!(gone.iter().all(|p| (p.y - 30).abs() <= 5));
        }
    }

    /// A blade held at an angle cuts in its own plane: level, slanted or
    /// upright, whatever the grain.
    #[test]
    fn a_held_blade_cuts_in_its_plane() {
        let w = trunk(12);
        let wood = |m| timber(m);
        let bits = |b: IVec3| w.brick(b).map_or([0; 8], |b| b.bits_where(&wood));
        let at = (25..48).map(|x| IVec3::new(x, 30, 48)).find(|&p| wood(w.material(p))).unwrap();
        let mut found = vec![];
        for edge in [IVec3::new(0, 0, -64), IVec3::new(0, 45, -45), IVec3::new(0, 64, 0), IVec3::new(0, 64, -10)] {
            let (gone, _) = blow(&|p| wood(w.material(p)), bits, at, IVec3::X * 64, edge, 8, 1);
            assert!(gone.len() > 20, "{edge}: {}", gone.len());
            let n = gone.len() as f32;
            let mean = gone.iter().fold(Vec3::ZERO, |m, p| m + p.as_vec3() / n);
            let spread = gone.iter().fold(Vec3::ZERO, |m, p| m + (p.as_vec3() - mean).powf(2.0) / n);
            let zy = gone.iter().fold(0.0, |m, p| m + (p.z as f32 - mean.z) * (p.y as f32 - mean.y) / n);
            found.push((spread, zy / spread.z.max(1e-3)));
        }
        let [(level, _), (_, slant), (upright, _), (nearly, _)] = found[..] else { unreachable!() };
        assert!(level.z > 3.0 * level.y, "level: {found:?}");
        assert!((-1.3..-0.7).contains(&slant), "slanted: {found:?}");
        assert!(upright.y > 3.0 * upright.z, "upright: {found:?}");
        assert!(nearly.y > 3.0 * nearly.z, "a few degrees off upright stays straight: {found:?}");
    }

    // The box of bricks a blow reads must hold its wedge at any size.
    #[test]
    fn any_bite_stays_in_the_bricks_read() {
        let w = trunk(12);
        let wood = |m| timber(m);
        for bite in [1, 2, 7, 25, 100] {
            for dir in [IVec3::X, IVec3::new(3, -9, 2), IVec3::new(0, 1, 0), IVec3::new(-7, 1, 7)] {
                let bits = |b: IVec3| w.brick(b).map_or([0; 8], |b| b.bits_where(&wood));
                let (gone, _) = blow(&|p| wood(w.material(p)), bits, IVec3::new(48, 30, 48), dir, IVec3::ZERO, bite, 2);
                assert!(gone.iter().all(|&p| wood(w.material(p))));
            }
        }
    }

    #[test]
    fn a_break_leaves_an_uneven_stump() {
        let mut sim = Sim::new(trunk(7));
        fell(&mut sim, 24, 4);
        let top = |x: i32, z: i32| (10..70).rev().find(|&y| timber(sim.world.material(IVec3::new(x, y, z))));
        let tops: FastSet<i32> = (41..=55).flat_map(|x| (41..=55).map(move |z| (x, z))).filter_map(|(x, z)| top(x, z)).collect();
        assert!(tops.len() >= 3, "{tops:?}");
    }

    #[test]
    fn a_blow_spares_the_ground_and_the_next_tree() {
        let mut w = trunk(3);
        w.fill_box(IVec3::new(53, 10, 44), IVec3::new(58, 60, 52), PLANKS);
        let before = w.material_counts();
        let mut sim = Sim::new(w);
        fell(&mut sim, 12, 5);
        let after = sim.world.material_counts();
        assert_eq!(after[&DIRT], before[&DIRT]);
        assert_eq!(after[&PLANKS], before[&PLANKS]);
    }

    #[test]
    fn a_hull_is_holed_before_it_breaks_and_the_log_replays() {
        let mut cells = vec![];
        for x in 0..26 {
            for z in 0..14 {
                for y in 0..6 {
                    if y < 2 || z == 0 || z == 13 {
                        cells.push((IVec3::new(x, y, z), if y < 2 { PLANKS } else { LOG }));
                    }
                }
            }
        }
        let run = |commands: Option<Vec<_>>| {
            let mut sim = Sim::new(trunk(1));
            sim.spawn_body(VoxelBody::from_local(0, IVec3::new(26, 6, 14), &cells, Vec3::new(10., 12., 10.), Quat::IDENTITY));
            let replay = commands.is_some();
            for c in commands.into_iter().flatten() {
                sim.submit_timed(c);
            }
            let mut blows = 0;
            for _ in 0..30 {
                if !replay && sim.bodies.len() == 1 {
                    let b = &sim.bodies[0];
                    let hit = (0..14).flat_map(|z| [5, 4, 3, 2, 1, 0].map(|y| IVec3::new(12, y, z))).find(|&p| b.get(p) != AIR);
                    if let Some(local) = hit {
                        sim.submit(Command::Hew { body: 1, local, dir: IVec3::new(0, -20, 60), edge: IVec3::ZERO, bite: 3 });
                        blows += 1;
                    }
                }
                sim.step();
            }
            (sim, blows)
        };
        let (sim, blows) = run(None);
        assert!((6..=30).contains(&blows), "{blows}");
        assert!(sim.bodies.len() >= 2);
        let log = parse_replay(&write_replay(&sim.log)).unwrap();
        assert_eq!(log, sim.log);
        assert_eq!(run(Some(log)).0.digest(), sim.digest());
    }

    #[test]
    fn a_hole_through_the_middle_does_not_count_as_a_break() {
        let mut w = trunk(12);
        // Two sound webs stand beside an opened notch with a loose sliver.
        w.fill_box(IVec3::new(0, 29, 42), IVec3::new(96, 32, 55), AIR);
        w.fill_box(IVec3::new(47, 29, 48), IVec3::new(48, 32, 49), LOG);
        let (writes, broke) = standing(&w, IVec3::new(47, 30, 48), IVec3::new(64, -10, 0), IVec3::ZERO, 3);
        assert!(broke.is_none() && !writes.is_empty());
        let mut w = trunk(12);
        w.fill_box(IVec3::new(0, 29, 37), IVec3::new(96, 32, 96), AIR);
        assert!(standing(&w, IVec3::new(48, 30, 36), IVec3::new(64, -10, 0), IVec3::ZERO, 3).1.is_some());
    }

    /// The blade's angle sets the plane of the notch: held level it cuts
    /// across an upright trunk, held upright it cuts a groove down it.
    #[test]
    fn the_blade_angle_sets_the_plane_of_the_notch() {
        let w = trunk(7);
        let wood = |m| timber(m);
        let at = IVec3::new(48, 30, 41);
        let spread = |edge: IVec3| {
            let (gone, _) = standing(&w, at, IVec3::new(0, -8, 64), edge, 3);
            assert!(!gone.is_empty(), "{edge}");
            assert!(gone.iter().all(|&(p, m)| m == AIR || m == HEARTWOOD || wood(w.material(p))));
            let cut: Vec<IVec3> = gone.iter().filter(|g| g.1 == AIR).map(|g| g.0).collect();
            let lo = cut.iter().copied().reduce(IVec3::min).unwrap();
            let hi = cut.iter().copied().reduce(IVec3::max).unwrap();
            hi - lo + IVec3::ONE
        };
        let level = spread(IVec3::new(64, 0, 0));
        let upright = spread(IVec3::new(0, 64, 0));
        assert_eq!(spread(IVec3::ZERO), level, "level is the cut across the grain of a standing trunk");
        assert!(level.x > level.y, "a level blade cuts sideways: {level}");
        assert!(upright.y > upright.x, "an upright blade cuts a groove down the trunk: {upright}");
    }
}
