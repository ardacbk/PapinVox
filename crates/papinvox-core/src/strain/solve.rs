//! The equations of a frame of stiff blocks, six for each: solved exactly,
//! for several loads at a time.
//!
//! The matrix is taken apart by nested dissection: a plane through the
//! structure parts it in two halves that know nothing of each other but for
//! the blocks in between, and so on with each half. What is worked out for
//! the halves goes into small dense matrices ("fronts"), those of one level
//! side by side. No order of threads changes a bit of the result.

use glam::DVec3;
use rayon::prelude::*;
use std::sync::Arc;

/// What one block does to another: 6 x 6, by column.
pub(super) type Block = [[f64; 6]; 6];

/// Halves this small are not parted further.
const LEAF: usize = 12;
/// Columns of a front worked out together.
const PANEL: usize = 24;
/// Fronts of this many rows share their work out.
const WIDE: usize = 480;

/// In which order the blocks are worked out, and what each step touches.
pub(super) struct Plan {
    fronts: Vec<Front>,
    /// The fronts of each level, the leaves first.
    levels: Vec<Vec<u32>>,
    /// The place of each block in the order.
    place: Vec<u32>,
    /// Multiplications and additions it takes: what the time goes by.
    pub flops: u64,
    /// Numbers there are in it when it is taken apart.
    pub fill: u64,
}

#[derive(Default)]
struct Front {
    /// Its own blocks: these places in the order.
    from: u32,
    count: u32,
    /// The later blocks it reaches, by their places, in order.
    edge: Vec<u32>,
    kids: Vec<u32>,
    level: usize,
}

impl Plan {
    /// For blocks `at` these places, `links` between them.
    pub fn new(at: &[DVec3], links: &[(u32, u32)]) -> Self {
        let n = at.len();
        let mut start = vec![0_u32; n + 1];
        for &(a, b) in links {
            start[a as usize + 1] += 1;
            start[b as usize + 1] += 1;
        }
        (0..n).for_each(|i| start[i + 1] += start[i]);
        let mut fill = start.clone();
        let mut near = vec![0_u32; 2 * links.len()];
        for &(a, b) in links {
            for (a, b) in [(a, b), (b, a)] {
                near[fill[a as usize] as usize] = b;
                fill[a as usize] += 1;
            }
        }
        let mut cut = Cut {
            at,
            near: |i: u32| &near[start[i as usize] as usize..start[i as usize + 1] as usize],
            side: vec![0; n],
            stamp: 0,
            order: vec![],
            fronts: vec![],
        };
        let mut all: Vec<u32> = (0..n as u32).collect();
        if n > 0 {
            cut.part(&mut all);
        }
        let Cut { order, mut fronts, .. } = cut;
        let mut place = vec![0_u32; n];
        order.iter().enumerate().for_each(|(k, &i)| place[i as usize] = k as u32);
        let mut levels: Vec<Vec<u32>> = vec![];
        let (mut flops, mut fill) = (0, 0);
        for f in 0..fronts.len() {
            let (from, end) = (fronts[f].from, fronts[f].from + fronts[f].count);
            let own = order[from as usize..end as usize].iter();
            let mut edge: Vec<u32> = own.flat_map(|&i| &near[start[i as usize] as usize..start[i as usize + 1] as usize]).map(|&j| place[j as usize]).collect();
            let mut level = 0;
            for &k in &fronts[f].kids {
                edge.extend(&fronts[k as usize].edge);
                level = level.max(fronts[k as usize].level + 1);
            }
            edge.retain(|&p| p >= end);
            edge.sort_unstable();
            edge.dedup();
            let (own, rest) = (6 * u64::from(end - from), 6 * edge.len() as u64);
            flops += own * (own * own / 3 + own * rest + rest * rest);
            fill += own * (own / 2 + rest);
            (fronts[f].edge, fronts[f].level) = (edge, level);
            levels.resize_with(levels.len().max(level + 1), Vec::new);
            levels[level].push(f as u32);
        }
        Self { fronts, levels, place, flops, fill }
    }
}

struct Cut<'a, F: Fn(u32) -> &'a [u32]> {
    at: &'a [DVec3],
    near: F,
    /// Which half a block is in, by the stamp of the cut.
    side: Vec<u32>,
    stamp: u32,
    order: Vec<u32>,
    fronts: Vec<Front>,
}

impl<'a, F: Fn(u32) -> &'a [u32]> Cut<'a, F> {
    /// Part `of`; returns the front that is worked out last.
    fn part(&mut self, of: &mut [u32]) -> u32 {
        let mut kids = vec![];
        let own: Vec<u32>;
        if of.len() <= LEAF {
            own = of.to_vec();
        } else {
            let (lo, hi) = of.iter().fold((DVec3::MAX, DVec3::MIN), |(a, b), &i| (a.min(self.at[i as usize]), b.max(self.at[i as usize])));
            let size = hi - lo;
            let axis = (0..3).fold(0, |best, a| if size[a] > size[best] { a } else { best });
            of.sort_unstable_by(|&a, &b| self.at[a as usize][axis].total_cmp(&self.at[b as usize][axis]).then(a.cmp(&b)));
            // a cut between two layers, near the middle, parts cleanest
            let at = |k: usize| self.at[of[k] as usize][axis];
            let (n, middle) = (of.len(), of.len() / 2);
            let width = |k: usize| at(k) - at(k - 1);
            let split =
                (n / 3..=2 * n / 3).max_by(|&a, &b| width(a).total_cmp(&width(b)).then(b.abs_diff(middle).cmp(&a.abs_diff(middle)))).unwrap_or(middle).max(1);
            self.stamp += 2;
            let (low, high) = (self.stamp, self.stamp + 1);
            of.iter().enumerate().for_each(|(k, &i)| self.side[i as usize] = if k < split { low } else { high });
            let rim = |me: &[u32], other: u32| -> Vec<u32> {
                me.iter().copied().filter(|&i| (self.near)(i).iter().any(|&j| self.side[j as usize] == other)).collect()
            };
            let (a, b) = (rim(&of[..split], high), rim(&of[split..], low));
            own = if a.len() <= b.len() { a } else { b };
            own.iter().for_each(|&i| self.side[i as usize] = 0);
            let (mut left, mut right): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
            for &i in of.iter() {
                match self.side[i as usize] {
                    s if s == low => left.push(i),
                    s if s == high => right.push(i),
                    _ => {}
                }
            }
            for half in [&mut left, &mut right] {
                if !half.is_empty() {
                    kids.push(self.part(half));
                }
            }
        }
        let from = self.order.len() as u32;
        self.order.extend(&own);
        self.fronts.push(Front { from, count: own.len() as u32, edge: vec![], kids, level: 0 });
        self.fronts.len() as u32 - 1
    }
}

/// The matrix taken apart.
pub(super) struct Factor {
    plan: Arc<Plan>,
    /// The own columns of each front, by column, all its rows.
    lower: Vec<Vec<f64>>,
}

impl Factor {
    /// The matrix has `diag` on its diagonal and `off` for (row, column)
    /// blocks, each pair of blocks once or more.
    pub fn new(plan: &Arc<Plan>, diag: &[Block], off: &[(u32, u32, Block)]) -> Self {
        // what comes into each front from the matrix itself
        let mut owner = vec![0_u32; diag.len()];
        for (f, front) in plan.fronts.iter().enumerate() {
            owner[front.from as usize..(front.from + front.count) as usize].fill(f as u32);
        }
        let mut given: Vec<Vec<(u32, u32, usize, bool)>> = vec![vec![]; plan.fronts.len()];
        for (k, &(r, c, _)) in off.iter().enumerate() {
            let (r, c) = (plan.place[r as usize], plan.place[c as usize]);
            // (by the column that is worked out first)
            let (row, col, turned) = if r > c { (r, c, false) } else { (c, r, true) };
            given[owner[col as usize] as usize].push((row, col, k, turned));
        }
        let mut at = vec![0_u32; diag.len()];
        plan.place.iter().enumerate().for_each(|(i, &p)| at[p as usize] = i as u32);
        let mut lower: Vec<Vec<f64>> = vec![vec![]; plan.fronts.len()];
        let mut passed: Vec<Vec<f64>> = vec![vec![]; plan.fronts.len()];
        for level in &plan.levels {
            let done: Vec<(Vec<f64>, Vec<f64>)> = level
                .par_iter()
                .with_max_len(1)
                .map(|&f| {
                    let front = &plan.fronts[f as usize];
                    let blocks = front.count as usize + front.edge.len();
                    let rows = 6 * blocks;
                    let mut m = vec![0.0; rows * rows];
                    let mut put = |row: usize, col: usize, b: &Block, turned: bool| {
                        for j in 0..6 {
                            for i in 0..6 {
                                m[(6 * col + j) * rows + 6 * row + i] += if turned { b[i][j] } else { b[j][i] };
                            }
                        }
                    };
                    let local = |p: u32| front.local(p);
                    for k in 0..front.count {
                        put(k as usize, k as usize, &diag[at[(front.from + k) as usize] as usize], false);
                    }
                    for &(row, col, k, turned) in &given[f as usize] {
                        put(local(row), local(col), &off[k].2, turned);
                    }
                    for &k in &front.kids {
                        let (kid, own) = (&plan.fronts[k as usize], &passed[k as usize]);
                        let n = 6 * kid.edge.len();
                        let to: Vec<usize> = kid.edge.iter().flat_map(|&p| (0..6).map(move |i| 6 * local(p) + i)).collect();
                        for (j, &c) in to.iter().enumerate() {
                            for i in j..n {
                                m[c * rows + to[i]] += own[j * n + i];
                            }
                        }
                    }
                    let own = 6 * front.count as usize;
                    eliminate(&mut m, rows, own);
                    let left = rows - own;
                    let mut rest = vec![0.0; left * left];
                    for j in 0..left {
                        rest[j * left + j..(j + 1) * left].copy_from_slice(&m[(own + j) * rows + own + j..(own + j + 1) * rows]);
                    }
                    m.truncate(own * rows);
                    m.shrink_to_fit();
                    (m, rest)
                })
                .collect();
            for (&f, (m, rest)) in level.iter().zip(done) {
                (lower[f as usize], passed[f as usize]) = (m, rest);
                plan.fronts[f as usize].kids.iter().for_each(|&k| passed[k as usize] = vec![]);
            }
        }
        Self { plan: plan.clone(), lower }
    }

    /// Solve for the loads in `x`, which become the displacements: by block,
    /// by equation, by load.
    pub fn solve<const K: usize>(&self, x: &mut [[[f64; K]; 6]]) {
        let n = x.len();
        let mut y = vec![[0.0; K]; 6 * n];
        for (i, &p) in self.plan.place.iter().enumerate() {
            y[6 * p as usize..6 * p as usize + 6].copy_from_slice(&x[i]);
        }
        let mut z: Vec<[f64; K]> = vec![];
        for (front, l) in self.plan.fronts.iter().zip(&self.lower) {
            let (own, rows, from) = (6 * front.count as usize, 6 * (front.count as usize + front.edge.len()), 6 * front.from as usize);
            z.clear();
            z.resize(rows - own, [0.0; K]);
            for j in 0..own {
                let col = &l[j * rows..(j + 1) * rows];
                let v = y[from + j].map(|v| v / col[j]);
                y[from + j] = v;
                for i in j + 1..own {
                    (0..K).for_each(|k| y[from + i][k] -= col[i] * v[k]);
                }
                for (z, &c) in z.iter_mut().zip(&col[own..]) {
                    (0..K).for_each(|k| z[k] += c * v[k]);
                }
            }
            for (z, &p) in z.chunks_exact(6).zip(&front.edge) {
                for i in 0..6 {
                    (0..K).for_each(|k| y[6 * p as usize + i][k] -= z[i][k]);
                }
            }
        }
        for (front, l) in self.plan.fronts.iter().zip(&self.lower).rev() {
            let (own, rows, from) = (6 * front.count as usize, 6 * (front.count as usize + front.edge.len()), 6 * front.from as usize);
            z.clear();
            z.extend(front.edge.iter().flat_map(|&p| 6 * p as usize..6 * p as usize + 6).map(|i| y[i]));
            for j in (0..own).rev() {
                let col = &l[j * rows..(j + 1) * rows];
                let mut v = y[from + j];
                for i in j + 1..own {
                    (0..K).for_each(|k| v[k] -= col[i] * y[from + i][k]);
                }
                for (z, &c) in z.iter().zip(&col[own..]) {
                    (0..K).for_each(|k| v[k] -= c * z[k]);
                }
                y[from + j] = v.map(|v| v / col[j]);
            }
        }
        for (i, &p) in self.plan.place.iter().enumerate() {
            x[i].copy_from_slice(&y[6 * p as usize..6 * p as usize + 6]);
        }
    }
}

/// A matrix taken apart, in half the memory, for one load at a time: near
/// enough to begin every step towards a balance with that is looked for
/// exactly. Each column begins at its diagonal.
pub(super) struct Light {
    plan: Arc<Plan>,
    lower: Vec<Vec<f32>>,
}

/// So many products are added up side by side, whatever the processor does at
/// once: the sum comes out the same everywhere.
const LANES: usize = 8;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; LANES];
    let (mut a, mut b) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    for (a, b) in (&mut a).zip(&mut b) {
        (0..LANES).for_each(|k| sums[k] += a[k] * b[k]);
    }
    sums.iter().sum::<f32>() + a.remainder().iter().zip(b.remainder()).map(|(a, b)| a * b).sum::<f32>()
}

impl Light {
    pub fn of(factor: &Factor) -> Self {
        let column = |(front, l): (&Front, &Vec<f64>)| {
            let own = 6 * front.count as usize;
            let rows = own + 6 * front.edge.len();
            (0..own).flat_map(|j| &l[j * rows + j..(j + 1) * rows]).map(|v| *v as f32).collect()
        };
        Self { plan: factor.plan.clone(), lower: factor.plan.fronts.iter().zip(&factor.lower).map(column).collect() }
    }

    /// Solve for the load in `x`, which becomes the displacements.
    pub fn solve(&self, x: &mut [[f64; 6]]) {
        let mut y = vec![0f32; 6 * x.len()];
        for (x, &p) in x.iter().zip(&self.plan.place) {
            y[6 * p as usize..6 * p as usize + 6].iter_mut().zip(x).for_each(|(y, x)| *y = *x as f32);
        }
        let mut z: Vec<f32> = vec![];
        for (front, l) in self.plan.fronts.iter().zip(&self.lower) {
            let (own, from) = (6 * front.count as usize, 6 * front.from as usize);
            z.clear();
            z.resize(6 * front.edge.len(), 0.0);
            let mine = &mut y[from..from + own];
            let mut l = &l[..];
            for j in 0..own {
                let (column, next) = l.split_at(own - j + z.len());
                l = next;
                let v = mine[j] / column[0];
                mine[j] = v;
                let (near, far) = column[1..].split_at(own - j - 1);
                mine[j + 1..].iter_mut().zip(near).for_each(|(y, c)| *y -= c * v);
                z.iter_mut().zip(far).for_each(|(z, c)| *z += c * v);
            }
            for (z, &p) in z.chunks_exact(6).zip(&front.edge) {
                y[6 * p as usize..6 * p as usize + 6].iter_mut().zip(z).for_each(|(y, z)| *y -= z);
            }
        }
        for (front, l) in self.plan.fronts.iter().zip(&self.lower).rev() {
            let (own, from) = (6 * front.count as usize, 6 * front.from as usize);
            z.clear();
            z.extend(front.edge.iter().flat_map(|&p| 6 * p as usize..6 * p as usize + 6).map(|i| y[i]));
            let mine = &mut y[from..from + own];
            let mut l = &l[..];
            for j in (0..own).rev() {
                let (before, column) = l.split_at(l.len() - (own - j + z.len()));
                l = before;
                let (near, far) = column[1..].split_at(own - j - 1);
                mine[j] = (mine[j] - dot(near, &mine[j + 1..]) - dot(far, &z)) / column[0];
            }
        }
        for (x, &p) in x.iter_mut().zip(&self.plan.place) {
            x.iter_mut().zip(&y[6 * p as usize..6 * p as usize + 6]).for_each(|(x, y)| *x = f64::from(*y));
        }
    }
}

impl Front {
    /// Where the block at place `p` of the order is among its rows.
    fn local(&self, p: u32) -> usize {
        if p < self.from + self.count {
            (p - self.from) as usize
        } else {
            self.count as usize + self.edge.binary_search(&p).expect("a block of the front")
        }
    }
}

/// Work the first `own` columns out of the lower half of a symmetric matrix
/// of `n` rows, by column: they become its Cholesky factor, and what is left
/// of the rest goes on to the next front.
fn eliminate(m: &mut [f64], n: usize, own: usize) {
    for first in (0..own).step_by(PANEL) {
        let last = (first + PANEL).min(own);
        for j in first..last {
            let (before, col) = m.split_at_mut(j * n);
            let col = &mut col[..n];
            for p in first..j {
                let l = &before[p * n..(p + 1) * n];
                let f = l[j];
                col[j..].iter_mut().zip(&l[j..]).for_each(|(c, l)| *c -= f * l);
            }
            // (what nothing holds, or next to nothing, stays where it is)
            let pivot = if col[j] > 1e-3 { col[j].sqrt() } else { 1e150 };
            col[j] = pivot;
            col[j + 1..].iter_mut().for_each(|c| *c /= pivot);
        }
        let (panel, rest) = m.split_at_mut(last * n);
        let panel = &panel[first * n..];
        let update = |(k, col): (usize, &mut [f64])| {
            let c = last + k;
            let col = &mut col[c..];
            let mut four = panel.chunks_exact(4 * n);
            for p in &mut four {
                let (a, b) = p.split_at(2 * n);
                let ((a, b), (c1, d)) = (a.split_at(n), b.split_at(n));
                let f = [a[c], b[c], c1[c], d[c]];
                let (a, b, c1, d) = (&a[c..], &b[c..], &c1[c..], &d[c..]);
                for (i, x) in col.iter_mut().enumerate() {
                    *x -= f[0] * a[i] + f[1] * b[i] + f[2] * c1[i] + f[3] * d[i];
                }
            }
            for l in four.remainder().chunks_exact(n) {
                let f = l[c];
                col.iter_mut().zip(&l[c..]).for_each(|(x, l)| *x -= f * l);
            }
        };
        if n - last >= WIDE {
            rest.par_chunks_exact_mut(n).with_min_len(8).enumerate().for_each(update);
        } else {
            rest.chunks_exact_mut(n).enumerate().for_each(update);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box of blocks on springs: what is solved for, put back into the
    /// equations, gives the loads.
    #[test]
    fn what_is_solved_fulfils_the_equations() {
        for size in [[1, 1, 1], [2, 1, 1], [9, 7, 1], [6, 11, 5]] {
            let [w, h, d] = size;
            let n = w * h * d;
            let place = |x: usize, y: usize, z: usize| (x + w * (y + h * z)) as u32;
            let mut rng = crate::rng::Rng::new(n as u64);
            let mut random = || f64::from(rng.f32());
            let (mut at, mut links) = (vec![], vec![]);
            for z in 0..d {
                for y in 0..h {
                    for x in 0..w {
                        at.push(DVec3::new(x as f64, y as f64, z as f64));
                        let me = place(x, y, z);
                        links.extend((x > 0).then(|| (me, place(x.max(1) - 1, y, z))));
                        links.extend((y > 0).then(|| (place(x, y.max(1) - 1, z), me)));
                        links.extend((z > 0).then(|| (me, place(x, y, z.max(1) - 1))));
                    }
                }
            }
            // springs of random stiffness in random directions
            let mut diag = vec![[[0.0; 6]; 6]; n];
            let mut off = vec![];
            for &(a, b) in &links {
                let mut block = [[0.0; 6]; 6];
                for _ in 0..6 {
                    let (k, v): (f64, [f64; 6]) = (1e6 * random(), std::array::from_fn(|_| random() - 0.5));
                    for j in 0..6 {
                        for i in 0..6 {
                            diag[a as usize][j][i] += k * v[i] * v[j];
                            diag[b as usize][j][i] += k * v[i] * v[j];
                            block[j][i] -= k * v[i] * v[j];
                        }
                    }
                }
                off.push((a, b, block));
            }
            for (end, held) in [(0, 1e5), (n - 1, 2e4)] {
                let block: &mut [[f64; 6]; 6] = &mut diag[end];
                block.iter_mut().enumerate().for_each(|(i, row)| row[i] += held);
            }
            let load: Vec<[[f64; 3]; 6]> = (0..n).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| random() - 0.5))).collect();
            let mut x = load.clone();
            let factor = Factor::new(&Arc::new(Plan::new(&at, &links)), &diag, &off);
            factor.solve(&mut x);
            // (and in half the memory nearly so)
            let mut light: Vec<[f64; 6]> = load.iter().map(|b| b.map(|e| e[1])).collect();
            Light::of(&factor).solve(&mut light);
            let far = |f: &dyn Fn(usize, usize) -> f64| (0..6 * n).map(|i| f(i / 6, i % 6).powi(2)).sum::<f64>().sqrt();
            let (off_by, all) = (far(&|i, a| light[i][a] - x[i][a][1]), far(&|i, a| x[i][a][1]));
            assert!(off_by < 0.02 * all, "{size:?}: {off_by} of {all}");
            let mut back = vec![[[0.0; 3]; 6]; n];
            let mut add = |r: usize, c: usize, b: &dyn Fn(usize, usize) -> f64| {
                for (i, j, k) in (0..6 * 6 * 3).map(|at| (at / 18, at / 3 % 6, at % 3)) {
                    back[r][i][k] += b(i, j) * x[c][j][k];
                }
            };
            for (i, block) in diag.iter().enumerate() {
                add(i, i, &|r, c| block[c][r]);
            }
            for (a, b, m) in &off {
                add(*a as usize, *b as usize, &|r, c| m[c][r]);
                add(*b as usize, *a as usize, &|r, c| m[r][c]);
            }
            for (a, b) in back.iter().flatten().flatten().zip(load.iter().flatten().flatten()) {
                assert!((a - b).abs() < 1e-6, "{size:?}: {a} {b}");
            }
        }
    }
}
