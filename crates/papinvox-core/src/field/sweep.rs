//! A round brush drawn from one point to the next in any direction. Its
//! edge is broken up by noise fixed to the world, so overlapping strokes
//! agree with each other and a long pull does not look extruded.
use super::*;
use crate::crew::share;
use crate::world::{cell_index_in_brick, Brick, BRICK};
use glam::Vec3;

/// Share of the radius that the noise can add or take away.
const ROUGH: f32 = 0.24;

// Ground to copy for new cells: the nearest along an axis from the start.
fn soil(patch: &Patch<'_>, at: IVec3, r: i32) -> Option<MaterialId> {
    let m = (0..=r).find_map(|i| FACES.iter().map(|&d| patch.material(at + d * i)).find(|&m| terrain(m)))?;
    Some(match m {
        GRASS | PATH | MOSS | SNOW => DIRT,
        _ => m,
    })
}

fn edge(p: IVec3, r: i32) -> f32 {
    let IVec3 { x, y, z } = p;
    let broad = grain(5 * x + 3 * y - z, 5 * z - 3 * y + 2 * x, (6 * r).max(12)) + grain(5 * y - 2 * x, 5 * x + 4 * z, (4 * r).max(12)) / 2;
    let fine = grain(6 * x - 3 * z + 2 * y, 6 * y + 3 * z - x, (3 * r / 2).max(8));
    1. + ROUGH * (0.55 * broad as f32 + 0.35 * fine as f32) / 128.
}

// The noise is smooth over many cells. Sample it on a coarse lattice fixed
// to the world and blend between the samples.
struct Rim {
    shift: i32,
    first: IVec3,
    dims: IVec3,
    samples: Vec<f32>,
}

impl Rim {
    fn new(lo: IVec3, hi: IVec3, r: i32) -> Self {
        let shift = (r / 7).max(1).ilog2() as i32;
        let s = IVec3::ONE << shift;
        let first = lo >> shift;
        let dims = (hi >> shift) - first + IVec3::splat(2);
        let layers = (0..dims.z).collect::<Vec<_>>();
        let plane = |&z: &i32| (0..dims.y).flat_map(|y| (0..dims.x).map(move |x| edge((first + IVec3::new(x, y, z)) * s, r))).collect::<Vec<_>>();
        let samples = share(&layers, plane).concat();
        Self { shift, first, dims, samples }
    }

    /// The least and the most it is anywhere in the brick at `base`: between
    /// samples it lies between them.
    fn range(&self, base: IVec3) -> (f32, f32) {
        let at = |p: IVec3| (p >> self.shift) - self.first;
        let (a, b) = (at(base).max(IVec3::ZERO), (at(base + IVec3::splat(BRICK - 1)) + IVec3::ONE).min(self.dims - IVec3::ONE));
        let mut range = (f32::MAX, f32::MIN);
        for (z, y) in (a.z..=b.z).flat_map(|z| (a.y..=b.y).map(move |y| (z, y))) {
            let row = ((z * self.dims.y + y) * self.dims.x) as usize;
            for &v in &self.samples[row + a.x as usize..=row + b.x as usize] {
                range = (range.0.min(v), range.1.max(v));
            }
        }
        range
    }

    #[inline]
    fn at(&self, p: IVec3) -> f32 {
        let c = p >> self.shift;
        let f = (p - (c << self.shift)).as_vec3() / (1 << self.shift) as f32;
        let c = c - self.first;
        let (dx, dy) = (self.dims.x as usize, (self.dims.x * self.dims.y) as usize);
        let i = c.x as usize + c.y as usize * dx + c.z as usize * dy;
        let v = &self.samples;
        let row = |i: usize| v[i] + (v[i + 1] - v[i]) * f.x;
        let plane = |i: usize| {
            let a = row(i);
            a + (row(i + dx) - a) * f.y
        };
        let a = plane(i);
        a + (plane(i + dy) - a) * f.z
    }
}

// The scan already visits cells in x order. Compress each row on its
// worker and only merge in the occasional turf run from the row above.
fn append(runs: &mut StrokeRuns, p: IVec3, m: MaterialId) {
    match runs.last_mut() {
        Some((q, n, v)) if *v == m && *q + IVec3::X * *n as i32 == p => *n += 1,
        _ => runs.push((p, 1, m)),
    }
}

/// A ball drawn along a line, its edge roughened.
struct Capsule {
    at: IVec3,
    /// The box round it, from `at`.
    lo: IVec3,
    hi: IVec3,
    line: Vec3,
    inverse: f32,
    size: f32,
    /// Squares of the least and the largest radius it has.
    near: f32,
    far: f32,
    rim: Rim,
}

impl Capsule {
    fn new(at: IVec3, r: i32, to: IVec3) -> Self {
        let pad = IVec3::splat((r as f32 * (1. + ROUGH)).ceil() as i32);
        let (lo, hi) = (IVec3::ZERO.min(to) - pad, IVec3::ZERO.max(to) + pad);
        let line = to.as_vec3();
        let size = r as f32 + 0.3;
        Self {
            at,
            lo,
            hi,
            line,
            inverse: 1. / line.length_squared().max(1.),
            size,
            near: (size * (1. - ROUGH)).powi(2),
            far: (size * (1. + ROUGH)).powi(2),
            rim: Rim::new(at + lo, at + hi, r),
        }
    }

    /// Square of the distance of `v`, from `at`, to its line.
    #[inline]
    fn distance2(&self, v: Vec3) -> f32 {
        (v - self.line * (v.dot(self.line) * self.inverse).clamp(0., 1.)).length_squared()
    }

    /// Is the cell `p` in it, which is so far from the line?
    #[inline]
    fn holds(&self, p: IVec3, distance2: f32) -> bool {
        distance2 <= self.near || distance2 <= self.far && distance2 <= (self.size * self.rim.at(p)).powi(2)
    }

    /// Those of the cells `of` in the brick at `base` that are in it.
    fn cells(&self, base: IVec3, mut of: [u64; 8]) -> [u64; 8] {
        let d = base - self.at;
        // (no cell's middle is further than this from the brick's)
        const HALF: f32 = 6.1;
        let middle = self.distance2(d.as_vec3() + Vec3::splat(3.5)).sqrt();
        if middle - HALF > self.far.sqrt() {
            return [0; 8];
        }
        // the brick's part of the box
        let (a, b) = ((self.lo - d).max(IVec3::ZERO), (self.hi - d).min(IVec3::splat(BRICK - 1)));
        if a.cmpgt(b).any() {
            return [0; 8];
        }
        let row = (255u64 << a.x) & (255u64 >> (7 - b.x));
        let layer = (a.y..=b.y).fold(0, |w, y| w | row << (8 * y));
        for (z, w) in (0..).zip(&mut of) {
            *w &= if (a.z..=b.z).contains(&z) { layer } else { 0 };
        }
        // It has to be asked cell by cell only where the edge runs through.
        let (least, most) = self.rim.range(base);
        let radius = |rim: f32| (self.size * rim).clamp(self.near.sqrt(), self.far.sqrt());
        if middle + HALF < radius(least) {
            return of;
        }
        if middle - HALF > radius(most) {
            return [0; 8];
        }
        for (z, w) in (0..).zip(&mut of) {
            let mut left = *w;
            while left != 0 {
                let bit = left.trailing_zeros() as i32;
                left &= left - 1;
                let c = IVec3::new(bit % 8, bit / 8, z);
                if !self.holds(base + c, self.distance2((d + c).as_vec3())) {
                    *w &= !(1 << bit);
                }
            }
        }
        of
    }
}

/// What the brush cuts out, by the brick, in z, y, x order.
pub(super) fn cut(world: &Patch<'_>, at: IVec3, r: i32, to: IVec3) -> Vec<crate::world::Patch> {
    let shape = Capsule::new(at, r, to);
    let (first, last) = ((at + shape.lo) >> 3i32, (at + shape.hi) >> 3i32);
    let layer = |&z: &i32| {
        let mut out = vec![];
        for (y, x) in (first.y..=last.y).flat_map(|y| (first.x..=last.x).map(move |x| (y, x))) {
            let brick = IVec3::new(x, y, z);
            let base = brick * BRICK;
            let there = match world.brick(base) {
                None | Some(Brick::Empty) => continue,
                Some(b) => b.bits_where(&|m| !wildflower(m) && crate::material::blocks_ray(m)),
            };
            let cells = shape.cells(base, there);
            if cells != [0; 8] {
                out.push(crate::world::Patch { brick, cells, material: AIR });
            }
        }
        out
    };
    share(&(first.z..=last.z).collect::<Vec<_>>(), layer).concat()
}

/// What the brush puts in, along x, in z, y, x order.
pub(super) fn grow(patch: &Patch<'_>, at: IVec3, r: i32, to: IVec3) -> StrokeRuns {
    let Some(fill) = soil(patch, at, r) else { return vec![] };
    let shape = Capsule::new(at, r, to);
    let Capsule { lo, hi, line, inverse, far, .. } = shape;
    let outside = (far.sqrt() + BRICK as f32 * 0.5).powi(2);
    let slab = |z: i32| {
        let mut writes = Vec::new();
        let mut turf = Vec::new();
        for y in lo.y..=hi.y {
            // A brick's width at a time: most are out of reach, or filled
            // with what this stroke leaves alone.
            let mut x = lo.x;
            while x <= hi.x {
                let start = x;
                let p = at + IVec3::new(x, y, z);
                x += BRICK - p.x.rem_euclid(BRICK);
                let mid = Vec3::new(start as f32 + BRICK as f32 * 0.5, y as f32, z as f32);
                let t = (mid.dot(line) * inverse).clamp(0., 1.);
                if (mid - line * t).length_squared() > outside {
                    continue;
                }
                let Some(brick) = patch.brick(p) else { continue };
                match *brick {
                    Brick::Uniform(m) if !is_empty(m) && !wildflower(m) => continue,
                    _ => {}
                }
                for x in start..x.min(hi.x + 1) {
                    let d = IVec3::new(x, y, z);
                    let v = d.as_vec3();
                    let t = v.dot(line) * inverse;
                    // Growth starts flat, so it does not come out behind a
                    // thin wall. The round end before it has filled the rest.
                    if t < 0. {
                        continue;
                    }
                    let t = t.clamp(0., 1.);
                    let d2 = (v - line * t).length_squared();
                    if d2 > far {
                        continue;
                    }
                    let p = at + d;
                    let m = brick.get(cell_index_in_brick(split_cell(p).1));
                    if !(is_empty(m) || wildflower(m)) || !shape.holds(p, d2) {
                        continue;
                    }
                    append(&mut writes, p, fill);
                    // Turf does not live on under new ground.
                    let below = p - IVec3::Y;
                    if matches!(patch.material(below), GRASS | MOSS | PATH | SNOW) {
                        append(&mut turf, below, DIRT);
                    }
                }
            }
        }
        if !turf.is_empty() {
            writes.extend(turf);
            writes.sort_unstable_by_key(|(p, _, _)| (p.y, p.x));
        }
        writes
    };
    let slabs = (lo.z..=hi.z).collect::<Vec<_>>();
    share(&slabs, |&z| slab(z)).concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::{parse_replay, write_replay};
    use crate::sim::{Command, Sim};

    fn cliff() -> World {
        let mut w = World::with_chunks(IVec3::new(3, 3, 3));
        w.fill_box(IVec3::ZERO, IVec3::new(96, 10, 96), DIRT);
        w.fill_box(IVec3::new(0, 10, 0), IVec3::new(96, 11, 96), GRASS);
        w.fill_box(IVec3::new(0, 11, 0), IVec3::new(20, 80, 96), STONE);
        w
    }

    #[test]
    fn masked_cuts_match_cell_sampling_in_order() {
        let mut world = cliff();
        world.fill_box(IVec3::new(16, 6, 30), IVec3::new(23, 19, 46), WATER);
        world.fill_box(IVec3::new(21, 11, 39), IVec3::new(23, 17, 42), FLOWER_RED);
        let sim = Sim::new(world);
        let at = IVec3::new(21, 16, 39);
        for (r, to) in [(4, IVec3::ZERO), (13, IVec3::new(9, -6, 1)), (24, IVec3::new(-11, 10, -3))] {
            let patch = Patch::new(&sim.world, at, r + 7);
            let pad = IVec3::splat((r as f32 * (1. + ROUGH)).ceil() as i32);
            let (lo, hi) = (IVec3::ZERO.min(to) - pad, IVec3::ZERO.max(to) + pad);
            let rim = Rim::new(at + lo, at + hi, r);
            let line = to.as_vec3();
            let inv = 1. / line.length_squared().max(1.);
            let mut expected = vec![];
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        let d = IVec3::new(x, y, z);
                        let p = at + d;
                        let m = patch.material(p);
                        let v = d.as_vec3();
                        let d2 = (v - line * (v.dot(line) * inv).clamp(0., 1.)).length_squared();
                        if !wildflower(m) && crate::material::blocks_ray(m) && d2 <= ((r as f32 + 0.3) * rim.at(p)).powi(2) {
                            append(&mut expected, p, AIR);
                        }
                    }
                }
            }
            let runs: StrokeRuns = sim.world.changed_by(&cut(&patch, at, r, to)).iter().map(|r| (r.start, r.len, r.new)).collect();
            let mut joined = vec![];
            runs.iter().flat_map(|&(p, n, m)| (0..n as i32).map(move |k| (p + IVec3::X * k, m))).for_each(|(p, m)| append(&mut joined, p, m));
            assert_eq!(joined, expected);
        }
    }

    #[test]
    fn an_arch_bends_from_a_cliff_to_the_ground_and_replays() {
        let mut sim = Sim::new(cliff());
        let points = [(18, 50), (26, 51), (34, 49), (41, 43), (45, 34), (46, 24), (46, 13)].map(|(x, y)| IVec3::new(x, y, 48));
        for (i, p) in points.windows(2).enumerate() {
            sim.submit(Command::Stroke { op_id: 1 + i as u64, at: p[0], radius: 5, mode: Stroke::Sweep { to: p[1] - p[0], cut: false } });
            sim.step();
        }
        for p in points {
            assert_eq!(sim.world.material(p), STONE);
        }
        assert_eq!(sim.world.material(IVec3::new(30, 30, 48)), AIR, "open under the arch");
        assert_eq!(sim.world.material(IVec3::new(46, 10, 48)), DIRT);
        let before = sim.world.material_counts();
        let log = parse_replay(&write_replay(&sim.log)).unwrap();
        assert_eq!(log, sim.log);
        let mut again = Sim::new(cliff());
        log.into_iter().for_each(|c| again.submit_timed(c));
        (0..sim.tick).for_each(|_| drop(again.step()));
        assert_eq!(again.world.material_counts(), before);
        assert_eq!(again.digest(), sim.digest());
    }

    #[test]
    fn a_tunnel_curves_and_its_wall_is_uneven_but_whole() {
        let w = cliff();
        let (at, to) = (IVec3::new(19, 40, 40), IVec3::new(-9, -6, 7));
        let writes = plan(&w, at, 8, Stroke::Sweep { to, cut: true });
        assert!(writes.iter().all(|&(p, m)| m == AIR && w.material(p) == STONE));
        for i in 0..=3 {
            assert!(writes.contains(&(at + to * i / 3, AIR)));
        }
        let widths: FastSet<usize> = (-4..=2).map(|y| writes.iter().filter(|(p, _)| p.x == 14 && p.y == 37 + y).count()).collect();
        assert!(widths.len() > 2);
    }

    #[test]
    fn nothing_grows_out_of_thin_air() {
        let w = cliff();
        let mode = Stroke::Sweep { to: IVec3::X * 4, cut: false };
        assert!(plan(&w, IVec3::new(60, 60, 60), 6, mode).is_empty());
    }
}
