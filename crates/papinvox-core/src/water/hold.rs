//! Water a body carries: in the buckets of a wheel, in a tub, in a boat.
//!
//! It lies in 5 cm pockets of the body's own frame, so it turns with the
//! body. A board thinner than a pocket still holds: whether water gets from
//! one pocket to the next is read along the lanes between their middles.
//! Water runs to where its surface would lie lower, gravity being whatever
//! way is down for the body at the moment, and leaves over the rim.

use super::fall::Drop;
use super::PART;
use crate::body::VoxelBody;
use crate::material::blocks_ray;
use crate::VOXEL_M;
use glam::{IVec3, Vec3};
use std::collections::BTreeMap;

/// Edge of a pocket, cells.
pub(crate) const POCKET: i32 = 4;
/// Share of the difference in level that runs over in a step.
const RUN: f32 = 0.35;
/// Water that leaves in smaller lots than this waits, units.
const LOT: i32 = 12 * PART;

/// The water in one body, by pocket (x, y, z).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Held {
    pub pockets: BTreeMap<(i32, i32, i32), i32>,
    /// The middle of it in the world, cells.
    pub at: Vec3,
}

impl Held {
    pub fn units(&self) -> i64 {
        self.pockets.values().map(|&v| i64::from(v)).sum()
    }

    /// Where in the world the water lies (cells), and how much is there.
    pub fn places<'a>(&'a self, b: &'a VoxelBody) -> impl Iterator<Item = (Vec3, i32)> + 'a {
        self.pockets.iter().map(|(&(x, y, z), &v)| (b.to_world((IVec3::new(x, y, z).as_vec3() + 0.5) * POCKET as f32), v))
    }
}

/// Open cells of a pocket of body `b`.
fn room(b: &VoxelBody, p: IVec3) -> i32 {
    let o = p * POCKET;
    let mut n = 0;
    for z in 0..POCKET {
        for y in 0..POCKET {
            for x in 0..POCKET {
                n += i32::from(!blocks_ray(b.get(o + IVec3::new(x, y, z))));
            }
        }
    }
    n
}

/// Free lanes (of 16) between a pocket and the next one along `axis`.
fn lanes(b: &VoxelBody, p: IVec3, axis: usize, side: i32) -> i32 {
    let low = if side > 0 { p } else { p - IVec3::AXES[axis] };
    let (u, v) = (IVec3::AXES[(axis + 1) % 3], IVec3::AXES[(axis + 2) % 3]);
    let o = low * POCKET + IVec3::AXES[axis] * (POCKET / 2);
    let mut n = 0;
    for i in 0..POCKET {
        for j in 0..POCKET {
            n += i32::from((0..POCKET).all(|k| !blocks_ray(b.get(o + u * i + v * j + IVec3::AXES[axis] * k))));
        }
    }
    n
}

/// Shape of the pockets water has been in, until the body changes.
#[derive(Default)]
pub(crate) struct Shape {
    revision: u64,
    /// Open cells of a pocket and the free lanes to its six sides.
    known: crate::fasthash::FastMap<IVec3, (i32, [i32; 6])>,
}

impl Shape {
    fn of(&mut self, b: &VoxelBody, p: IVec3) -> (i32, [i32; 6]) {
        if self.revision != b.revision {
            self.revision = b.revision;
            self.known.clear();
        }
        *self.known.entry(p).or_insert_with(|| {
            let side = |k: usize| lanes(b, p, k / 2, if k.is_multiple_of(2) { -1 } else { 1 });
            (room(b, p), std::array::from_fn(side))
        })
    }
}

impl Held {
    /// Catch water at the open cell `cell` of the body.
    pub(crate) fn catch(&mut self, cell: IVec3, units: i32) {
        let p = cell.div_euclid(IVec3::splat(POCKET));
        *self.pockets.entry((p.x, p.y, p.z)).or_insert(0) += units;
    }

    /// Let the water run for a tick. What leaves the body goes to `out`.
    pub(crate) fn run(&mut self, b: &VoxelBody, shape: &mut Shape, out: &mut Vec<Drop>) {
        let up = b.rot.inverse() * Vec3::Y;
        let size = (b.dims + IVec3::splat(POCKET - 1)) / POCKET;
        // height of a full pocket, and where a pocket's floor lies over the
        // body's origin, in pockets
        let tall = up.abs().element_sum();
        let floor = |p: IVec3| up.dot(p.as_vec3() + 0.5) - 0.5 * tall;
        let mut order: Vec<IVec3> = self.pockets.keys().map(|&(x, y, z)| IVec3::new(x, y, z)).collect();
        // from the lowest up, so that what runs out makes room at once
        order.sort_by(|&a, &c| floor(a).total_cmp(&floor(c)).then((a.x, a.y, a.z).cmp(&(c.x, c.y, c.z))));
        let mut lots: BTreeMap<(i32, i32, i32), (i32, Vec3)> = BTreeMap::new();
        for p in order {
            let key = (p.x, p.y, p.z);
            let mut v = self.pockets.get(&key).copied().unwrap_or(0);
            if v == 0 {
                continue;
            }
            let outside = p.cmplt(IVec3::ZERO).any() || p.cmpge(size).any();
            let (cells, sides) = shape.of(b, p);
            let most = (cells.max(1)) * PART;
            let level = floor(p) + tall * v as f32 / most as f32;
            let mut leave = if outside { v } else { 0 };
            if !outside {
                // the ways out, the steepest first
                let mut ways: [(f32, usize); 6] = std::array::from_fn(|k| {
                    let d = if k % 2 == 0 { -1.0 } else { 1.0 };
                    (up[k / 2] * d, k)
                });
                ways.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                for (slope, k) in ways {
                    if v == 0 || sides[k] < 2 {
                        continue;
                    }
                    let q = p + IVec3::AXES[k / 2] * if k.is_multiple_of(2) { -1 } else { 1 };
                    let (into, _) = shape.of(b, q);
                    let there = self.pockets.get(&(q.x, q.y, q.z)).copied().unwrap_or(0);
                    let full = into.max(1) * PART;
                    let level_there = floor(q) + tall * there as f32 / full as f32;
                    let drop = level - level_there;
                    // straight down it falls, sideways it evens out
                    let share = if slope < -0.5 { 1.0 } else { RUN * (drop / tall).clamp(0.0, 1.0) };
                    if drop <= 0.02 {
                        continue;
                    }
                    let flow = ((v as f32 * share) as i32).max(1).min(v).min(full - there).min(sides[k] * 2 * PART);
                    if flow > 0 {
                        v -= flow;
                        *self.pockets.entry((q.x, q.y, q.z)).or_insert(0) += flow;
                    }
                }
                // more than it holds and nowhere to go
                if v > most {
                    leave = v - most;
                }
            }
            v -= leave;
            if leave > 0 {
                let part = p.div_euclid(IVec3::splat(4));
                let lot = lots.entry((part.x, part.y, part.z)).or_insert((0, Vec3::ZERO));
                lot.0 += leave;
                lot.1 += (p.as_vec3() + 0.5) * POCKET as f32 * leave as f32;
            }
            self.pockets.insert(key, v);
        }
        for (_, (units, at)) in lots {
            let local = at / units as f32;
            if units < LOT && self.pockets.len() > 1 {
                // a trickle gathers at the edge until it is worth a drop
                self.catch(local.floor().as_ivec3(), units);
                continue;
            }
            let pos = b.to_world(local);
            let vel = b.linvel + b.angvel.cross((pos - b.com_world()) * VOXEL_M);
            out.push(Drop { pos, vel, units, from: b.id, age: 0 });
        }
        self.pockets.retain(|_, v| *v > 0);
    }

    /// Water in the pockets that lie under the surface around the body, as
    /// told by `under`, belongs to that water: take it out.
    pub(crate) fn drown(&mut self, b: &VoxelBody, mut under: impl FnMut(Vec3) -> bool, mut give: impl FnMut(Vec3, i32)) {
        self.pockets.retain(|&(x, y, z), v| {
            let at = b.to_world((IVec3::new(x, y, z).as_vec3() + 0.5) * POCKET as f32);
            if under(at) {
                give(at, *v);
                return false;
            }
            true
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::PLANKS;
    use glam::Quat;

    /// A tub of boards one cell thick, open at the top.
    fn tub() -> VoxelBody {
        let d = IVec3::splat(24);
        let mut cells = vec![];
        for z in 0..d.z {
            for y in 0..d.y {
                for x in 0..d.x {
                    if x == 0 || z == 0 || y == 0 || x == d.x - 1 || z == d.z - 1 {
                        cells.push((IVec3::new(x, y, z), PLANKS));
                    }
                }
            }
        }
        VoxelBody::from_local(1, d, &cells, Vec3::splat(100.0), Quat::IDENTITY)
    }

    #[test]
    fn a_tub_holds_its_water_and_tipped_over_loses_it() {
        let mut b = tub();
        let (mut held, mut shape, mut out) = (Held::default(), Shape::default(), vec![]);
        let half = 22 * 22 * 10 * PART;
        for _ in 0..100 {
            held.catch(IVec3::new(12, 20, 12), half / 100);
            held.run(&b, &mut shape, &mut out);
        }
        for _ in 0..200 {
            held.run(&b, &mut shape, &mut out);
        }
        assert!(out.is_empty(), "thin boards hold water: {} drops", out.len());
        assert_eq!(held.units(), i64::from(half / 100 * 100));
        // it lies level: every column of pockets holds about the same
        let column = |x: i32, z: i32| held.pockets.iter().filter(|(k, _)| k.0 == x && k.2 == z).map(|(_, v)| *v).sum::<i32>();
        let (a, c) = (column(1, 1), column(4, 4));
        assert!((a - c).abs() < a / 5, "{a} and {c}");
        b.rot = Quat::from_rotation_z(2.6);
        for _ in 0..400 {
            held.run(&b, &mut shape, &mut out);
        }
        let spilt: i64 = out.iter().map(|d| i64::from(d.units)).sum();
        assert_eq!(held.units() + spilt, i64::from(half / 100 * 100), "none is lost");
        assert!(held.units() * 20 < spilt, "{} of it stayed in", held.units());
    }
}
