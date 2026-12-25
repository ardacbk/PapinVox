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
use smallvec::SmallVec;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::ops::Range;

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
#[derive(Default)]
pub struct Held {
    /// The middle of it in the world, cells.
    pub at: Vec3,
    /// The nooks water has been near, found as it gets to them. They are of
    /// the body as it was at `revision`.
    revision: Option<u64>,
    nooks: Vec<Nook>,
    /// Which of them are in a pocket.
    pockets: FastMap<IVec3, Range<u32>>,
    /// Those with water, in the order of their cells.
    wet: Vec<u32>,
    /// Water by the cell it is at, not yet sorted into nooks.
    loose: Vec<(IVec3, i32)>,
}

/// A part of a pocket that no board runs through.
struct Nook {
    /// The first of its cells, by which it is known, and all of them.
    first: IVec3,
    cells: u64,
    units: i32,
    /// The ways out of it, once they are looked for.
    ways: Option<Ways>,
}

/// To which nook, and how many open cells side by side.
type Way = (u32, i32);

/// The ways out of a nook, side by side.
struct Ways {
    all: SmallVec<[Way; 6]>,
    /// Where those on each side end.
    ends: [u8; 6],
}

impl Ways {
    fn on(&self, k: usize) -> Range<usize> {
        usize::from(if k == 0 { 0 } else { self.ends[k - 1] })..usize::from(self.ends[k])
    }
}

impl Nook {
    /// Units that fit in.
    fn room(&self) -> i32 {
        self.cells.count_ones() as i32 * PART
    }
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

/// How a body lies: which way is up for it.
struct Lie {
    up: Vec3,
    /// Height of a pocket, in pockets.
    tall: f32,
    /// The sides, from the one that is the most nearly straight down up.
    sides: [usize; 6],
    size: IVec3,
}

impl Lie {
    fn of(b: &VoxelBody) -> Self {
        let up = b.rot.inverse() * Vec3::Y;
        let steep = |k: &usize| up.dot(side(*k).as_vec3());
        let mut sides = [0, 1, 2, 3, 4, 5];
        sides.sort_by(|i, k| steep(i).total_cmp(&steep(k)));
        Self { up, tall: up.abs().element_sum(), sides, size: (b.dims + IVec3::splat(POCKET - 1)) / POCKET }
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
    from: u32,
}

impl Held {
    /// Water by the cells it is at, as [`Held::stored`] tells.
    pub(crate) fn of(at: Vec3, loose: Vec<(IVec3, i32)>) -> Self {
        Self { at, loose, ..Self::default() }
    }

    pub fn units(&self) -> i64 {
        self.wet.iter().map(|&n| i64::from(self.nooks[n as usize].units)).chain(self.loose.iter().map(|l| i64::from(l.1))).sum()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.wet.is_empty() && self.loose.is_empty()
    }

    /// The first cell of each nook with water, and the units in it.
    pub(crate) fn stored(&self) -> impl Iterator<Item = (IVec3, i32)> + '_ {
        let nooks = self.wet.iter().map(|&n| &self.nooks[n as usize]);
        nooks.map(|n| (n.first, n.units)).chain(self.loose.iter().copied())
    }

    /// Where in the body the water lies (cells), and how much is there.
    pub fn inside(&self) -> impl Iterator<Item = (Vec3, i32)> + '_ {
        self.stored().map(|(n, v)| (middle(n), v))
    }

    /// The nooks in pocket `p`; one without cells where all of it is solid.
    fn pocket(&mut self, b: &VoxelBody, p: IVec3) -> Range<u32> {
        if let Some(there) = self.pockets.get(&p) {
            return there.clone();
        }
        let from = self.nooks.len() as u32;
        let cell = |i: i32| p * POCKET + IVec3::new(i & 3, i >> 2 & 3, i >> 4);
        let mut open = (0..64).filter(|&i| !blocks_ray(b.get(cell(i)))).fold(0u64, |m, i| m | 1 << i);
        if open == 0 {
            self.nooks.push(Nook { first: cell(0), cells: 0, units: 0, ways: None });
        }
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
            self.nooks.push(Nook { first, cells: nook, units: 0, ways: None });
            open &= !nook;
        }
        let there = from..self.nooks.len() as u32;
        self.pockets.insert(p, there.clone());
        there
    }

    /// Look for the ways out of nook `n`.
    fn look(&mut self, b: &VoxelBody, n: u32) {
        let Nook { first, cells, ref ways, .. } = self.nooks[n as usize];
        if ways.is_some() {
            return;
        }
        let mut ways = Ways { all: SmallVec::new(), ends: [0; 6] };
        for k in 0..6 {
            let face = next(cells, k, true);
            let there = self.pocket(b, pocket(first) + side(k));
            let width = |to: u32| (face & self.nooks[to as usize].cells).count_ones() as i32;
            ways.all.extend(there.map(|to| (to, width(to))).filter(|w| w.1 >= CRACK));
            ways.ends[k] = ways.all.len() as u8;
        }
        self.nooks[n as usize].ways = Some(ways);
    }

    /// The ways out of nook `n` on side `k`.
    fn ways(&mut self, b: &VoxelBody, n: u32, k: usize) -> SmallVec<[Way; 4]> {
        self.look(b, n);
        let ways = self.nooks[n as usize].ways.as_ref().expect("it was looked for");
        ways.all[ways.on(k)].iter().copied().collect()
    }

    fn put(&mut self, n: u32, units: i32) {
        let nook = &mut self.nooks[n as usize];
        if nook.units == 0 && units != 0 {
            self.wet.push(n);
        }
        nook.units += units;
    }

    /// Catch water at the open cell `cell` of the body.
    pub(crate) fn catch(&mut self, b: &VoxelBody, cell: IVec3, units: i32) {
        self.know(b);
        let l = cell - pocket(cell) * POCKET;
        let bit = 1u64 << (l.x + 4 * l.y + 16 * l.z);
        let there = self.pocket(b, pocket(cell));
        let nooks = &self.nooks[there.start as usize..there.end as usize];
        // (were the cell solid, the largest nook beside it)
        let largest = || nooks.iter().enumerate().rev().max_by_key(|n| n.1.cells.count_ones()).map_or(0, |n| n.0);
        let n = nooks.iter().position(|n| n.cells & bit != 0).unwrap_or_else(largest);
        self.put(there.start + n as u32, units);
    }

    /// The nooks are those of the body as it is now. (Cut or broken, it has
    /// others: the water is in those then.)
    fn know(&mut self, b: &VoxelBody) {
        if self.revision == Some(b.revision) && self.loose.is_empty() {
            return;
        }
        let all: Vec<_> = self.stored().collect();
        *self = Self { at: self.at, revision: Some(b.revision), ..Self::default() };
        for (cell, units) in all {
            self.catch(b, cell, units);
        }
    }

    /// Only the nooks with water are wet, in the order of their cells (what
    /// is added up over them comes out the same after a save).
    fn dry(&mut self) {
        let nooks = &self.nooks;
        self.wet.retain(|&n| nooks[n as usize].units > 0);
        self.wet.sort_unstable_by_key(|&n| nooks[n as usize].first.to_array());
        self.wet.dedup();
    }

    /// Let the water run for a tick. What leaves the body goes to `out`.
    pub(crate) fn run(&mut self, b: &VoxelBody, out: &mut Vec<Drop>) {
        self.know(b);
        let lie = Lie::of(b);
        let mut order: Vec<_> = self.wet.iter().map(|&n| (lie.rank(self.nooks[n as usize].first), n)).collect();
        // from the lowest up, so that what runs out makes room at once
        order.sort_unstable();
        let mut lots: BTreeMap<(i32, i32, i32), Lot> = BTreeMap::new();
        let mut leaves = |n: u32, first: IVec3, units: i32| {
            let lot = lots.entry(pocket(first).div_euclid(IVec3::splat(4)).into()).or_default();
            lot.units += units;
            lot.sum += middle(first) * units as f32;
            lot.from = n;
        };
        for (_, n) in order {
            let first = self.nooks[n as usize].first;
            let mut v = self.nooks[n as usize].units;
            if v == 0 {
                continue;
            }
            if self.falls(b, &lie, n) {
                leaves(n, first, v);
                self.nooks[n as usize].units = 0;
                continue;
            }
            let most = self.nooks[n as usize].room();
            let floor = lie.floor(first);
            let level = floor + lie.tall * v as f32 / most.max(1) as f32;
            'out: for k in lie.sides {
                let steep = lie.up.dot(side(k).as_vec3());
                for (to, width) in self.ways(b, n, k) {
                    if v == 0 {
                        break 'out;
                    }
                    let (room, there) = (self.nooks[to as usize].room(), self.nooks[to as usize].units);
                    let drop = level - floor - steep - lie.tall * there as f32 / room.max(1) as f32;
                    if drop <= 0.02 {
                        continue;
                    }
                    // straight down it falls, sideways it evens out
                    let share = if steep < -0.5 { 1.0 } else { RUN * (drop / lie.tall).clamp(0.0, 1.0) };
                    let flow = ((v as f32 * share) as i32).max(1).min(v).min(room - there).min(width * 2 * PART);
                    if flow > 0 {
                        v -= flow;
                        self.put(to, flow);
                    }
                }
            }
            self.nooks[n as usize].units = v.min(most);
            if v > most {
                if let Some((at, units)) = self.fill(b, &lie, n, v - most) {
                    leaves(at, self.nooks[at as usize].first, units);
                }
            }
        }
        for lot in lots.into_values() {
            if lot.units < LOT && self.wet.len() > 1 {
                // a trickle gathers at the edge until it is worth a drop
                self.put(lot.from, lot.units);
                continue;
            }
            // (between two nooks there may be a board)
            let mid = lot.sum / lot.units as f32;
            let solid = blocks_ray(b.get(mid.floor().as_ivec3()));
            let pos = b.to_world(if solid { self.nooks[lot.from as usize].first.as_vec3() + 0.5 } else { mid });
            let vel = b.linvel + b.angvel.cross((pos - b.com_world()) * VOXEL_M);
            out.push(Drop { pos, vel, units: lot.units, from: 0, age: 0 });
        }
        self.dry();
    }

    /// Whether nothing holds water up at `n`: it is past the body, or two
    /// pockets below it are open and dry.
    fn falls(&mut self, b: &VoxelBody, lie: &Lie, mut n: u32) -> bool {
        for _ in 0..2 {
            if lie.outside(self.nooks[n as usize].first) {
                return true;
            }
            match self.ways(b, n, lie.sides[0]).into_iter().max_by_key(|w| w.1) {
                Some((to, _)) if self.nooks[to as usize].units == 0 => n = to,
                _ => return false,
            }
        }
        true
    }

    /// Water that does not fit into the nook `from` fills up what it can get
    /// to, the lowest place first. What comes to a place it falls from is
    /// given back, with that place; what finds no room yet stays in `from`.
    fn fill(&mut self, b: &VoxelBody, lie: &Lie, from: u32, mut units: i32) -> Option<(u32, i32)> {
        let rank = |held: &Self, n: u32| Reverse((lie.rank(held.nooks[n as usize].first), n));
        let mut edge = BinaryHeap::from([rank(self, from)]);
        let mut seen = FastSet::from_iter([from]);
        while seen.len() < REACH {
            let Some(Reverse((_, n))) = edge.pop() else { break };
            if self.falls(b, lie, n) {
                return Some((n, units));
            }
            let nook = &self.nooks[n as usize];
            let more = units.min(nook.room() - nook.units).max(0);
            self.put(n, more);
            units -= more;
            if units == 0 {
                return None;
            }
            for k in 0..6 {
                for (to, _) in self.ways(b, n, k) {
                    if seen.insert(to) {
                        edge.push(rank(self, to));
                    }
                }
            }
        }
        self.put(from, units);
        None
    }

    /// Water in the nooks that lie under the surface around the body, as
    /// told by `under`, belongs to that water: take it out.
    pub(crate) fn drown(&mut self, b: &VoxelBody, mut under: impl FnMut(Vec3) -> bool, mut give: impl FnMut(Vec3, i32)) {
        let nooks = &mut self.nooks;
        self.wet.retain(|&n| {
            let nook = &mut nooks[n as usize];
            let at = b.to_world(middle(nook.first));
            let sinks = under(at);
            if sinks {
                give(at, std::mem::take(&mut nook.units));
            }
            !sinks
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
        let (mut held, mut out) = (Held::default(), vec![]);
        // more than thirty pockets hold, all in one of them
        let gush = 22 * 22 * 5 * PART;
        held.catch(&b, IVec3::new(4, 3, 4), gush);
        for _ in 0..3 {
            held.run(&b, &mut out);
        }
        assert!(out.is_empty(), "it splashed out: {}", out.iter().map(|d| d.units).sum::<i32>() / PART);
        assert_eq!(held.units(), i64::from(gush));
        assert!(held.stored().all(|(n, _)| n.y < 3 * POCKET), "it stands in heaps");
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
            let (mut held, mut out) = (Held::default(), vec![]);
            let units = 4000 * PART;
            for _ in 0..100 {
                held.catch(&b, IVec3::new(39, (slant + 3.0) as i32, 8), units / 100);
                held.run(&b, &mut out);
            }
            for _ in 0..600 {
                held.run(&b, &mut out);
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
        let (mut held, mut out) = (Held::default(), vec![]);
        for _ in 0..200 {
            held.catch(&b, IVec3::new(8, 44, 12), 64 * PART);
            held.run(&b, &mut out);
        }
        let spilt: i64 = out.iter().map(|d| i64::from(d.units)).sum();
        assert_eq!(held.units() + spilt, i64::from(200 * 64 * PART));
        assert!(spilt > held.units(), "it runs over");
        assert!(out.iter().all(|d| d.pos.y > 134.0), "the body carried it down");
    }

    #[test]
    fn a_tub_holds_its_water_and_tipped_over_loses_it() {
        let mut b = tub();
        let (mut held, mut out) = (Held::default(), vec![]);
        let half = 22 * 22 * 10 * PART;
        for _ in 0..100 {
            held.catch(&b, IVec3::new(12, 3, 12), half / 100);
            held.run(&b, &mut out);
        }
        for _ in 0..200 {
            held.run(&b, &mut out);
        }
        assert!(out.is_empty(), "thin boards hold water: {} drops", out.len());
        assert_eq!(held.units(), i64::from(half / 100 * 100));
        // it lies level: every column of pockets holds about the same
        let column = |x: i32, z: i32| held.stored().filter(|(n, _)| (n.x / POCKET, n.z / POCKET) == (x, z)).map(|(_, v)| v).sum::<i32>();
        let (a, c) = (column(1, 1), column(4, 4));
        assert!((a - c).abs() < a / 5, "{a} and {c}");
        b.rot = Quat::from_rotation_z(2.6);
        for _ in 0..400 {
            held.run(&b, &mut out);
        }
        let spilt: i64 = out.iter().map(|d| i64::from(d.units)).sum();
        assert_eq!(held.units() + spilt, i64::from(half / 100 * 100), "none is lost");
        assert!(held.units() * 20 < spilt, "{} of it stayed in", held.units());
    }
}
