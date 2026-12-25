//! Which leaves go with wood that comes loose: those nearer to it than to
//! any other that carries, at most [`REACH`] away. The way is through leaves,
//! counted by the cube of 4³ cells: 5 cm of a crown several metres wide.

use super::bricks::{grow, spill, CellSet, Land, WAYS};
use super::cubes::{corners, cube, faces, shifts, Lump, Lumps};
use crate::bits::{and, any, less, or, Bits};
use crate::world::World;
use crate::RES;
use glam::IVec3;

/// How far from the loose wood its leaves are, in cubes (2 m).
const REACH: u8 = (20 * RES / 4) as u8;
/// Not reached, and only just too far.
const NOT: u8 = u8::MAX;
const BEYOND: u8 = REACH + 1;
/// Lumps or bricks gone over in a unit of work.
const PASSED: usize = 8;

/// How many cubes a lump is away.
#[derive(Clone, Copy)]
struct Away {
    /// From the loose wood.
    own: u8,
    /// From anything else that carries, where that is less.
    other: u8,
}

pub(super) struct Crown {
    /// The part: the frame, and in the end the leaves that are its own.
    part: CellSet,
    /// The frame's bricks whose leaves are yet to be found.
    frame: Vec<(IVec3, Bits)>,
    leaves: Lumps,
    away: Vec<Away>,
    /// The lumps reached, nearest first, from the loose wood and then from
    /// everything else, and how many of them were gone on from.
    reached: Vec<u32>,
    next: usize,
    /// Those that touch something else that carries.
    contacts: Vec<u32>,
    others: bool,
    /// Lumps shared out.
    shared: usize,
    beyond: Vec<(IVec3, Bits)>,
}

/// (`loose`: the parts that came loose before.)
fn look<'a>(world: &'a World, land: &'a mut Land, loose: &'a CellSet, part: &'a CellSet) -> impl FnMut(IVec3) -> [Bits; 2] + 'a {
    |b| {
        let (look, gone) = (land.look(world, b), loose.of(b));
        [less(&look.leaf, &gone), less(&look.carry, &or(&gone, &part.of(b)))]
    }
}

impl Crown {
    /// The leaves that go with the loose cells `frame`.
    pub(super) fn new(frame: CellSet) -> Self {
        Self {
            frame: frame.sorted(),
            part: frame,
            leaves: Lumps::default(),
            away: vec![],
            reached: vec![],
            next: 0,
            contacts: vec![],
            others: false,
            shared: 0,
            beyond: vec![],
        }
    }

    /// A lump is so many cubes from the loose wood, or from the others.
    fn reach(&mut self, i: u32, far: u8) {
        self.away.resize(self.leaves.len(), Away { own: NOT, other: NOT });
        let away = &mut self.away[i as usize];
        if self.others {
            // (the loose wood wins ties: past one there is nothing to gain)
            if far < away.own && away.own <= REACH && away.other == NOT {
                away.other = far;
                self.reached.push(i);
            }
        } else if away.own == NOT {
            away.own = far;
            if far <= REACH {
                self.reached.push(i);
            }
        }
    }

    /// The leaves that touch these cells of the frame are nearest to it.
    fn seed(&mut self, world: &World, land: &mut Land, loose: &CellSet, b: IVec3, cells: &Bits) {
        let beside = WAYS.iter().enumerate().map(|(way, &d)| (b + d, spill(cells, way)));
        for (b, touched) in std::iter::once((b, grow(cells))).chain(beside) {
            let leaves = and(&touched, &less(&land.look(world, b).leaf, &loose.of(b)));
            if !any(&leaves) {
                continue;
            }
            let first = self.leaves.cubes_of(b, &mut look(world, land, loose, &self.part));
            for (place, corner) in (first..).zip(corners()) {
                self.touch(place, cube(&leaves, corner * 4), 0);
            }
        }
    }

    /// The lumps that these cells of a cube are in are so far away.
    fn touch(&mut self, cube: u32, mut cells: u64, far: u8) {
        while cells != 0 {
            let i = self.leaves.at(cube, cells);
            cells &= !self.leaves.all[i as usize].cells;
            self.reach(i, far);
        }
    }

    /// Go on from a lump.
    fn pass(&mut self, world: &World, land: &mut Land, loose: &CellSet, i: u32) {
        let Lump { cube, cells } = self.leaves.all[i as usize];
        let Away { own, other } = self.away[i as usize];
        let end = self.leaves.end(cube);
        let mut contact = shifts(cells).iter().any(|m| m & end != 0);
        for (side, touched) in faces(cells).into_iter().enumerate().filter(|f| f.1 != 0) {
            let next = self.leaves.beside(cube, side, &mut look(world, land, loose, &self.part));
            contact |= touched & self.leaves.end(next) != 0;
            self.touch(next, touched & self.leaves.of(next), if self.others { other } else { own } + 1);
        }
        if contact && !self.others {
            self.contacts.push(i);
        }
    }

    /// Do a unit of work. True when all is shared out.
    pub(super) fn step(&mut self, world: &World, land: &mut Land, loose: &CellSet) -> bool {
        for _ in 0..PASSED {
            if let Some((b, cells)) = self.frame.pop() {
                self.seed(world, land, loose, b, &cells);
            } else if let Some(&i) = self.reached.get(self.next) {
                self.next += 1;
                self.pass(world, land, loose, i);
            } else if !self.others {
                // now from everything else, through what was reached
                (self.others, self.next) = (true, 0);
                self.reached.clear();
                std::mem::take(&mut self.contacts).into_iter().for_each(|i| self.reach(i, 0));
            } else if let Some(&Away { own, other }) = self.away.get(self.shared) {
                let (b, cells) = self.leaves.cells(self.shared as u32);
                if own == BEYOND {
                    self.beyond.push((b, cells));
                } else if own <= REACH && other == NOT {
                    self.part.add(b, &cells);
                }
                self.shared += 1;
            } else {
                return true;
            }
        }
        false
    }

    /// The part with its leaves, and the leaves beyond its reach.
    pub(super) fn finish(self) -> (CellSet, Vec<(IVec3, Bits)>) {
        (self.part, self.beyond)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::cells;
    use crate::fasthash::FastMap;
    use crate::material::ids::{LEAVES, LOG};
    use crate::world::BRICK;
    use std::collections::{HashSet, VecDeque};

    /// A crown between two trunks, with holes in it and a part that came
    /// loose before: every leaf goes where the cell by cell way, that costs
    /// one step into every other cube, says.
    #[test]
    fn leaves_go_with_the_nearest_wood_up_to_the_reach() {
        let mut world = World::with_chunks(IVec3::new(12, 1, 1));
        world.fill_box(IVec3::new(0, 4, 3), IVec3::new(370, 20, 26), LEAVES);
        let mut rng = crate::rng::Rng::new(3);
        for _ in 0..60_000 {
            world.set_raw(IVec3::new(rng.range_i32(0, 370), rng.range_i32(4, 20), rng.range_i32(3, 26)), crate::world::AIR);
        }
        let trunk = IVec3::new(12, 3, 10);
        let other = IVec3::new(61, 20, 11);
        for p in [trunk, other] {
            world.fill_box(p - IVec3::Y, p + IVec3::new(4, 1, 4), LOG);
        }
        let mut loose = CellSet::default();
        for y in 4..15 {
            loose.insert(IVec3::new(17, y, 10));
        }
        let leaf = |p: IVec3| world.material(p) == LEAVES && !loose.contains(&p);
        let own = |p: IVec3| p.cmpge(trunk - IVec3::Y).all() && p.cmplt(trunk + IVec3::new(4, 1, 4)).all();
        let flood = |seeds: Vec<IVec3>, allowed: &dyn Fn(IVec3) -> bool, limit: u32| {
            let mut far: FastMap<IVec3, u32> = FastMap::default();
            let mut open: VecDeque<_> = seeds.into_iter().map(|p| (p, 0)).collect();
            while let Some((p, d)) = open.pop_front() {
                if far.contains_key(&p) {
                    continue;
                }
                far.insert(p, d);
                for n in WAYS.map(|v| p + v).into_iter().filter(|&n| allowed(n) && !far.contains_key(&n)) {
                    match n >> 2 == p >> 2 {
                        true => open.push_front((n, d)),
                        false if d < limit => open.push_back((n, d + 1)),
                        false => {}
                    }
                }
            }
            far
        };
        let touching = |of: &dyn Fn(IVec3) -> bool| world_cells().filter(|&p| leaf(p) && WAYS.iter().any(|&d| of(p + d))).collect::<Vec<_>>();
        let near = flood(touching(&own), &leaf, u32::from(BEYOND));
        let reached = |p: IVec3| near.get(&p).is_some_and(|&d| d <= u32::from(REACH));
        // (land that is not loaded carries too)
        let others = |p: IVec3| !own(p) && (world.brick(p >> 3).is_none() || world.material(p) == LOG);
        let contacts = touching(&others).into_iter().filter(|&p| reached(p)).collect();
        let others = flood(contacts, &reached, u32::MAX);
        let mine: HashSet<_> = near.keys().copied().filter(|p| reached(*p) && others.get(p).is_none_or(|d| near[p] <= *d)).collect();
        let fringe: HashSet<_> = near.keys().copied().filter(|&p| !reached(p)).collect();

        let mut frame = CellSet::default();
        world_cells().filter(|&p| own(p)).for_each(|p| frame.insert(p));
        let wood = frame.len();
        let (mut crown, mut land) = (Crown::new(frame), Land::default());
        while !crown.step(&world, &mut land, &loose) {}
        let (part, beyond) = crown.finish();
        assert!(mine.len() > 1000 && mine.len() < near.len() - fringe.len(), "the other trunk has some");
        assert_eq!(part.len(), mine.len() + wood);
        assert!(mine.iter().all(|c| part.contains(c)));
        assert!(!fringe.is_empty());
        let beyond: HashSet<_> = beyond.into_iter().flat_map(|(b, m)| cells(m).map(move |c| b * BRICK + c)).collect();
        assert_eq!(beyond, fringe);
    }

    fn world_cells() -> impl Iterator<Item = IVec3> {
        (0..32).flat_map(|z| (0..32).flat_map(move |y| (0..12 * 32).map(move |x| IVec3::new(x, y, z))))
    }
}
