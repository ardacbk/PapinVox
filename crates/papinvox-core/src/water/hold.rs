//! Water a body carries: in the buckets of a wheel, in a tub, in a boat.
//!
//! It lies in 5 cm pockets of the body's own frame, so it turns with the
//! body. A board that runs through a pocket, however thin or slanting,
//! parts it into nooks that hold water each on its own. Water runs to where
//! its surface would lie lower, gravity being whatever way is down for the
//! body at the moment, and falls off as drops where nothing holds it up.

use super::fall::Drop;
use super::PART;
use crate::body::VoxelBody;
use crate::fasthash::{FastMap, FastSet};
use crate::material::blocks_ray;
use crate::VOXEL_M;
use glam::{IVec3, Vec3};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

/// Edge of a pocket, cells.
const POCKET: i32 = 4;
/// Share of the difference in level that runs over in a step.
const RUN: f32 = 0.35;
/// Water that leaves in smaller lots than this waits, units.
const LOT: i32 = 12 * PART;
/// So many nooks are looked at for room, at most, each time one runs over.
const REACH: usize = 160;
/// Narrower ways than this many cells let nothing through.
const CRACK: i32 = 2;

/// The water in one body.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Held {
    /// Units in each nook, by the first of its cells (x, y, z).
    pub nooks: BTreeMap<(i32, i32, i32), i32>,
    /// The middle of it in the world, cells.
    pub at: Vec3,
}

/// Step to the next pocket on side `k`: -x +x -y +y -z +z.
fn side(k: usize) -> IVec3 {
    IVec3::AXES[k / 2] * if k.is_multiple_of(2) { -1 } else { 1 }
}

/// The pocket the cell `c` is in, and its middle in cells.
fn pocket(c: IVec3) -> IVec3 {
    c.div_euclid(IVec3::splat(POCKET))
}

fn middle(c: IVec3) -> Vec3 {
    (pocket(c).as_vec3() + 0.5) * POCKET as f32
}

/// The cells of a pocket on its side `k`, as bits x + 4 y + 16 z.
const FACES: [u64; 6] =
    [0x1111_1111_1111_1111, 0x8888_8888_8888_8888, 0x000F_000F_000F_000F, 0xF000_F000_F000_F000, 0x0000_0000_0000_FFFF, 0xFFFF_0000_0000_0000];

/// The cells next to those of `m` on side `k`, within the pocket or, with
/// `over`, in the next one.
fn next(m: u64, k: usize, over: bool) -> u64 {
    let (m, step) = (if over { m & FACES[k] } else { m & !FACES[k] }, [1, 4, 16][k / 2]);
    match (k.is_multiple_of(2), over) {
        (true, false) => m >> step,
        (false, false) => m << step,
        (true, true) => m << (3 * step),
        (false, true) => m >> (3 * step),
    }
}

/// A way from a nook to one in the next pocket.
#[derive(Clone, Copy)]
struct Way {
    side: usize,
    to: IVec3,
    /// Open cells side by side.
    width: i32,
}

/// The nooks water has been in, until the body changes.
#[derive(Default)]
pub(crate) struct Shape {
    revision: u64,
    /// The first cell and the cells of every nook, by pocket.
    pockets: FastMap<IVec3, Vec<(IVec3, u64)>>,
    /// How many cells a nook has, and the ways out of it.
    nooks: FastMap<IVec3, (i32, Vec<Way>)>,
}

impl Shape {
    fn pocket(&mut self, b: &VoxelBody, p: IVec3) -> &[(IVec3, u64)] {
        self.pockets.entry(p).or_insert_with(|| {
            let cell = |i: i32| p * POCKET + IVec3::new(i & 3, i >> 2 & 3, i >> 4);
            let mut open = (0..64).filter(|&i| !blocks_ray(b.get(cell(i)))).fold(0u64, |m, i| m | 1 << i);
            let mut nooks = vec![];
            while open != 0 {
                let mut nook = open & open.wrapping_neg();
                let first = cell(nook.trailing_zeros() as i32);
                loop {
                    let more = (0..6).fold(nook, |m, k| m | next(nook, k, false)) & open;
                    if more == nook {
                        break;
                    }
                    nook = more;
                }
                nooks.push((first, nook));
                open &= !nook;
            }
            nooks
        })
    }

    /// The nook the cell `c` is in; were it solid, the largest beside it.
    fn nook(&mut self, b: &VoxelBody, c: IVec3) -> Option<IVec3> {
        let l = c - pocket(c) * POCKET;
        let bit = 1u64 << (l.x + 4 * l.y + 16 * l.z);
        let nooks = self.pocket(b, pocket(c));
        nooks.iter().find(|n| n.1 & bit != 0).or_else(|| nooks.iter().rev().max_by_key(|n| n.1.count_ones())).map(|n| n.0)
    }

    /// The size of the nook `n` and the ways out of it.
    fn of(&mut self, b: &VoxelBody, n: IVec3) -> (i32, &[Way]) {
        if !self.nooks.contains_key(&n) {
            let cells = self.pocket(b, pocket(n)).iter().find(|k| k.0 == n).map_or(0, |k| k.1);
            let mut ways = vec![];
            for k in 0..6 {
                let face = next(cells, k, true);
                let there = self.pocket(b, pocket(n) + side(k)).iter();
                ways.extend(there.map(|&(to, m)| Way { side: k, to, width: (face & m).count_ones() as i32 }).filter(|w| w.width >= CRACK));
            }
            self.nooks.insert(n, (cells.count_ones() as i32, ways));
        }
        let (cells, ways) = &self.nooks[&n];
        (*cells, ways)
    }
}

/// How a body lies: which way is up for it.
struct Lie {
    up: Vec3,
    /// Height of a pocket, in pockets.
    tall: f32,
    /// The side that is the most nearly straight down.
    down: usize,
    size: IVec3,
}

impl Lie {
    fn of(b: &VoxelBody) -> Self {
        let up = b.rot.inverse() * Vec3::Y;
        let steep = |k: &usize| up.dot(side(*k).as_vec3());
        let down = (0..6).min_by(|i, k| steep(i).total_cmp(&steep(k))).unwrap_or(2);
        Self { up, tall: up.abs().element_sum(), down, size: (b.dims + IVec3::splat(POCKET - 1)) / POCKET }
    }

    /// Where the floor of a nook's pocket lies over the body's origin, in
    /// pockets.
    fn floor(&self, n: IVec3) -> f32 {
        self.up.dot(pocket(n).as_vec3() + 0.5) - 0.5 * self.tall
    }

    /// To go through nooks from the lowest up.
    fn rank(&self, n: IVec3) -> (i32, [i32; 3]) {
        ((self.floor(n) * 1024.0) as i32, n.to_array())
    }

    fn outside(&self, n: IVec3) -> bool {
        let p = pocket(n);
        p.cmplt(IVec3::ZERO).any() || p.cmpge(self.size).any()
    }
}

/// Water on its way out of a body, from about one place.
#[derive(Default)]
struct Lot {
    units: i32,
    /// Where it came from, times how much, and the last of those nooks.
    sum: Vec3,
    from: IVec3,
}

impl Held {
    pub fn units(&self) -> i64 {
        self.nooks.values().map(|&v| i64::from(v)).sum()
    }

    /// Where in the world the water lies (cells), and how much is there.
    pub fn places<'a>(&'a self, b: &'a VoxelBody) -> impl Iterator<Item = (Vec3, i32)> + 'a {
        self.nooks.iter().map(|(&n, &v)| (b.to_world(middle(n.into())), v))
    }

    /// Catch water at the open cell `cell` of the body.
    pub(crate) fn catch(&mut self, b: &VoxelBody, shape: &mut Shape, cell: IVec3, units: i32) {
        let n = shape.nook(b, cell).unwrap_or(cell);
        *self.nooks.entry(n.into()).or_insert(0) += units;
    }

    fn holds(&self, n: IVec3) -> i32 {
        self.nooks.get(&n.into()).copied().unwrap_or(0)
    }

    /// The body was cut or broken: the water is in the nooks it has now.
    fn sort(&mut self, b: &VoxelBody, shape: &mut Shape) {
        *shape = Shape { revision: b.revision, ..Shape::default() };
        for (n, v) in std::mem::take(&mut self.nooks) {
            self.catch(b, shape, n.into(), v);
        }
    }

    /// Let the water run for a tick. What leaves the body goes to `out`.
    pub(crate) fn run(&mut self, b: &VoxelBody, shape: &mut Shape, out: &mut Vec<Drop>) {
        if shape.revision != b.revision {
            self.sort(b, shape);
        }
        let lie = Lie::of(b);
        let mut order: Vec<IVec3> = self.nooks.keys().map(|&n| n.into()).collect();
        // from the lowest up, so that what runs out makes room at once
        order.sort_by_cached_key(|&n| lie.rank(n));
        let mut lots: BTreeMap<(i32, i32, i32), Lot> = BTreeMap::new();
        let mut leaves = |n: IVec3, units: i32| {
            let lot = lots.entry(pocket(n).div_euclid(IVec3::splat(4)).into()).or_default();
            lot.units += units;
            lot.sum += middle(n) * units as f32;
            lot.from = n;
        };
        for n in order {
            let mut v = self.holds(n);
            if v == 0 {
                continue;
            }
            if self.falls(b, shape, &lie, n) {
                leaves(n, v);
                self.nooks.insert(n.into(), 0);
                continue;
            }
            let (cells, ways) = shape.of(b, n);
            let (most, mut ways) = (cells * PART, ways.to_vec());
            let level = lie.floor(n) + lie.tall * v as f32 / most.max(1) as f32;
            ways.sort_by(|a, c| lie.floor(a.to).total_cmp(&lie.floor(c.to)));
            for w in ways {
                let (room, there) = (shape.of(b, w.to).0 * PART, self.holds(w.to));
                let drop = level - lie.floor(w.to) - lie.tall * there as f32 / room.max(1) as f32;
                if v == 0 || drop <= 0.02 {
                    continue;
                }
                // straight down it falls, sideways it evens out
                let share = if lie.up.dot(side(w.side).as_vec3()) < -0.5 { 1.0 } else { RUN * (drop / lie.tall).clamp(0.0, 1.0) };
                let flow = ((v as f32 * share) as i32).max(1).min(v).min(room - there).min(w.width * 2 * PART);
                if flow > 0 {
                    v -= flow;
                    *self.nooks.entry(w.to.into()).or_insert(0) += flow;
                }
            }
            self.nooks.insert(n.into(), v.min(most));
            if v > most {
                if let Some((at, units)) = self.fill(b, shape, &lie, n, v - most) {
                    leaves(at, units);
                }
            }
        }
        for lot in lots.into_values() {
            if lot.units < LOT && self.nooks.len() > 1 {
                // a trickle gathers at the edge until it is worth a drop
                *self.nooks.entry(lot.from.into()).or_insert(0) += lot.units;
                continue;
            }
            // (between two nooks there may be a board)
            let mid = lot.sum / lot.units as f32;
            let solid = blocks_ray(b.get(mid.floor().as_ivec3()));
            let pos = b.to_world(if solid { lot.from.as_vec3() + 0.5 } else { mid });
            let vel = b.linvel + b.angvel.cross((pos - b.com_world()) * VOXEL_M);
            out.push(Drop { pos, vel, units: lot.units, from: 0, age: 0 });
        }
        self.nooks.retain(|_, v| *v > 0);
    }

    /// Whether nothing holds water up at `n`: it is past the body, or two
    /// pockets below it are open and dry.
    fn falls(&self, b: &VoxelBody, shape: &mut Shape, lie: &Lie, mut n: IVec3) -> bool {
        for _ in 0..2 {
            if lie.outside(n) {
                return true;
            }
            let below = shape.of(b, n).1.iter().filter(|w| w.side == lie.down).max_by_key(|w| w.width);
            match below {
                Some(w) if self.holds(w.to) == 0 => n = w.to,
                _ => return false,
            }
        }
        true
    }

    /// Water that does not fit into the nook `from` fills up what it can get
    /// to, the lowest place first. What comes to a place it falls from is
    /// given back, with that place; what finds no room yet stays in `from`.
    fn fill(&mut self, b: &VoxelBody, shape: &mut Shape, lie: &Lie, from: IVec3, mut units: i32) -> Option<(IVec3, i32)> {
        let mut edge = BinaryHeap::from([Reverse((lie.rank(from), from.to_array()))]);
        let mut seen = FastSet::from_iter([from]);
        while seen.len() < REACH {
            let Some(Reverse((_, n))) = edge.pop() else { break };
            let n = IVec3::from(n);
            if self.falls(b, shape, lie, n) {
                return Some((n, units));
            }
            let (cells, ways) = shape.of(b, n);
            let there = self.nooks.entry(n.into()).or_insert(0);
            let more = units.min(cells * PART - *there).max(0);
            *there += more;
            units -= more;
            if units == 0 {
                return None;
            }
            for w in ways {
                if seen.insert(w.to) {
                    edge.push(Reverse((lie.rank(w.to), w.to.to_array())));
                }
            }
        }
        *self.nooks.entry(from.into()).or_insert(0) += units;
        None
    }

    /// Water in the nooks that lie under the surface around the body, as
    /// told by `under`, belongs to that water: take it out.
    pub(crate) fn drown(&mut self, b: &VoxelBody, mut under: impl FnMut(Vec3) -> bool, mut give: impl FnMut(Vec3, i32)) {
        self.nooks.retain(|&n, v| {
            let at = b.to_world(middle(n.into()));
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
    fn a_gush_into_one_place_fills_the_tub_from_the_bottom() {
        let b = tub();
        let (mut held, mut shape, mut out) = (Held::default(), Shape::default(), vec![]);
        // more than thirty pockets hold, all in one of them
        let gush = 22 * 22 * 5 * PART;
        held.catch(&b, &mut shape, IVec3::new(4, 3, 4), gush);
        for _ in 0..3 {
            held.run(&b, &mut shape, &mut out);
        }
        assert!(out.is_empty(), "it splashed out: {}", out.iter().map(|d| d.units).sum::<i32>() / PART);
        assert_eq!(held.units(), i64::from(gush));
        assert!(held.nooks.keys().all(|n| n.1 < 3 * POCKET), "it stands in heaps");
    }

    #[test]
    fn a_thin_board_holds_however_it_slants() {
        // a V of boards one cell thick, at several slants, closed at its ends
        for slant in [0.4f32, 0.7, 1.0, 1.6, 2.5] {
            let d = IVec3::new(80, 40, 16);
            let all = (0..d.z).flat_map(|z| (0..d.y).flat_map(move |y| (0..d.x).map(move |x| IVec3::new(x, y, z))));
            let wall = |p: &IVec3| {
                let line = (p.x as f32 - 39.5).abs() * slant;
                let off = p.y as f32 - line;
                off >= 0.0 && (off < slant.max(1.0) || p.z == 0 || p.z == d.z - 1)
            };
            let cells: Vec<_> = all.filter(wall).map(|p| (p, PLANKS)).collect();
            let b = VoxelBody::from_local(1, d, &cells, Vec3::splat(100.0), Quat::IDENTITY);
            let (mut held, mut shape, mut out) = (Held::default(), Shape::default(), vec![]);
            let units = 4000 * PART;
            for _ in 0..100 {
                held.catch(&b, &mut shape, IVec3::new(39, (slant + 3.0) as i32, 8), units / 100);
                held.run(&b, &mut shape, &mut out);
            }
            for _ in 0..600 {
                held.run(&b, &mut shape, &mut out);
            }
            assert_eq!((out.len(), held.units()), (0, i64::from(units)), "slant {slant}");
        }
    }

    #[test]
    fn what_runs_over_the_rim_falls_free() {
        // a tray on a post: past its rim there is nothing below but air
        let d = IVec3::new(48, 48, 24);
        let tray = |p: &IVec3| p.x < 24 && (p.y >= 40 && (p.y == 40 || p.x == 0 || p.z == 0 || p.z == 23) || p.x < 4 && p.z < 4) || p.x == 47;
        let all = (0..d.z).flat_map(|z| (0..d.y).flat_map(move |y| (0..d.x).map(move |x| IVec3::new(x, y, z))));
        let cells: Vec<_> = all.filter(tray).map(|p| (p, PLANKS)).collect();
        let b = VoxelBody::from_local(1, d, &cells, Vec3::splat(100.0), Quat::IDENTITY);
        let (mut held, mut shape, mut out) = (Held::default(), Shape::default(), vec![]);
        for _ in 0..200 {
            held.catch(&b, &mut shape, IVec3::new(8, 44, 12), 64 * PART);
            held.run(&b, &mut shape, &mut out);
        }
        let spilt: i64 = out.iter().map(|d| i64::from(d.units)).sum();
        assert_eq!(held.units() + spilt, i64::from(200 * 64 * PART));
        assert!(spilt > held.units(), "it runs over");
        assert!(out.iter().all(|d| d.pos.y > 134.0), "the body carried it down");
    }

    #[test]
    fn a_tub_holds_its_water_and_tipped_over_loses_it() {
        let mut b = tub();
        let (mut held, mut shape, mut out) = (Held::default(), Shape::default(), vec![]);
        let half = 22 * 22 * 10 * PART;
        for _ in 0..100 {
            held.catch(&b, &mut shape, IVec3::new(12, 3, 12), half / 100);
            held.run(&b, &mut shape, &mut out);
        }
        for _ in 0..200 {
            held.run(&b, &mut shape, &mut out);
        }
        assert!(out.is_empty(), "thin boards hold water: {} drops", out.len());
        assert_eq!(held.units(), i64::from(half / 100 * 100));
        // it lies level: every column of pockets holds about the same
        let column = |x: i32, z: i32| held.nooks.iter().filter(|(n, _)| (n.0 / POCKET, n.2 / POCKET) == (x, z)).map(|(_, v)| *v).sum::<i32>();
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
