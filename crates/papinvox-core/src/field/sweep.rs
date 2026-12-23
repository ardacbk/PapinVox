//! A round brush drawn from one point to the next in any direction. Its
//! edge is broken up by noise fixed to the world, so overlapping strokes
//! agree with each other and a long pull does not look extruded.
use super::*;
use crate::gen::par_map_with_workers;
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

fn workers(r: i32) -> usize {
    if r < 24 {
        1
    } else {
        6
    }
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
        let samples =
            if dims.element_product() < 24000 { layers.iter().flat_map(plane).collect() } else { par_map_with_workers(&layers, workers(r), plane).concat() };
        Self { shift, first, dims, samples }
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

pub(super) fn sweep(patch: &Patch<'_>, at: IVec3, r: i32, to: IVec3, cut: bool) -> StrokeRuns {
    let fill = if cut { AIR } else { soil(patch, at, r).unwrap_or(AIR) };
    if !cut && fill == AIR {
        return vec![];
    }
    let pad = IVec3::splat((r as f32 * (1. + ROUGH)).ceil() as i32);
    let (lo, hi) = (IVec3::ZERO.min(to) - pad, IVec3::ZERO.max(to) + pad);
    let line = to.as_vec3();
    let inverse = 1. / line.length_squared().max(1.);
    let size = r as f32 + 0.3;
    let (near, far) = ((size * (1. - ROUGH)).powi(2), (size * (1. + ROUGH)).powi(2));
    let rim = Rim::new(at + lo, at + hi, r);
    // Each 8^3 brick fits in eight masks. Classify a whole brick
    // against the capsule, then visit only solid bits in the rough rim.
    // Emitting into separate rows keeps the original z,y,x edit order.
    if cut {
        let first = (at + lo) >> 3i32;
        let last = (at + hi) >> 3i32;
        let layers = (first.z..=last.z).collect::<Vec<_>>();
        let distance = |v: Vec3| (v - line * (v.dot(line) * inverse).clamp(0., 1.)).length_squared();
        // A cell centre is at most sqrt(3) * 3.5 from its brick centre.
        let outer = (far.sqrt() + 6.1).powi(2);
        let inner = (near.sqrt() - 6.1).max(0.).powi(2);
        let layer = |&bz: &i32| {
            let mut rows = vec![StrokeRuns::new(); (8 * (hi.y - lo.y + 1)) as usize];
            for by in first.y..=last.y {
                for bx in first.x..=last.x {
                    let base = IVec3::new(bx, by, bz) * BRICK;
                    let d = base - at;
                    let mid = distance(d.as_vec3() + Vec3::splat(3.5));
                    if mid > outer {
                        continue;
                    }
                    let Some(brick) = patch.brick(base) else { continue };
                    if matches!(brick, Brick::Empty) {
                        continue;
                    }
                    let mask = brick.bits_where(&|m| !wildflower(m) && crate::material::blocks_ray(m));
                    let a = (lo - d).max(IVec3::ZERO);
                    let b = (hi - d).min(IVec3::splat(7));
                    let clip = (255u64 << a.x) & (255u64 >> (7 - b.x));
                    for z in a.z..=b.z {
                        let word = mask[z as usize];
                        if word == 0 {
                            continue;
                        }
                        for y in a.y..=b.y {
                            let mut bits = (word >> (8 * y)) & clip;
                            if bits == 0 {
                                continue;
                            }
                            let row = &mut rows[(z * (hi.y - lo.y + 1) + d.y + y - lo.y) as usize];
                            let start = base + IVec3::new(0, y, z);
                            if mid >= inner {
                                let mut test = bits;
                                while test != 0 {
                                    let x = test.trailing_zeros() as i32;
                                    test &= test - 1;
                                    let p = start + IVec3::X * x;
                                    let d2 = distance((p - at).as_vec3());
                                    if d2 > far || d2 > near && d2 > (size * rim.at(p)).powi(2) {
                                        bits &= !(1 << x);
                                    }
                                }
                            }
                            while bits != 0 {
                                let x = bits.trailing_zeros();
                                let n = (bits >> x).trailing_ones();
                                let p = start + IVec3::X * x as i32;
                                match row.last_mut() {
                                    Some((q, len, _)) if *q + IVec3::X * *len as i32 == p => *len += n,
                                    _ => row.push((p, n, AIR)),
                                }
                                bits &= !(((1 << n) - 1) << x);
                            }
                        }
                    }
                }
            }
            rows.into_iter().flatten().collect::<StrokeRuns>()
        };
        return par_map_with_workers(&layers, workers(r), layer).into_iter().flatten().collect();
    }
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
                    Brick::Uniform(m) if m != AIR && !wildflower(m) => continue,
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
                    let open = m == AIR || wildflower(m);
                    let change = open && (m != AIR || patch.dry(p));
                    if !change || d2 > near && d2 > (size * rim.at(p)).powi(2) {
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
    par_map_with_workers(&slabs, workers(r), |&z| slab(z)).concat()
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
            let patch = Patch::new(&sim.world, &sim.water, at, r + 7);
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
            assert_eq!(sweep(&patch, at, r, to, true), expected);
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
        let water = Water::new();
        let (at, to) = (IVec3::new(19, 40, 40), IVec3::new(-9, -6, 7));
        let writes = plan(&w, &water, at, 8, Stroke::Sweep { to, cut: true });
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
        assert!(plan(&w, &Water::new(), IVec3::new(60, 60, 60), 6, mode).is_empty());
    }
}
