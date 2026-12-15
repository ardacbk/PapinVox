//! Whole objects in the world: a flower, a log, a mushroom, a bush. An object
//! is the face-connected set of cells whose materials belong to one family
//! (wood, leaves, flower, ...); the ground (stone, dirt, grass, sand, water)
//! is not one. [`crate::sim::Command::Object`] lifts an object out of the
//! world as a body or removes it whole.

use glam::IVec3;

use crate::fasthash::FastMap;
use crate::material::ids::*;
use crate::world::{MaterialId, World};

/// Most cells an object may have (larger ones are left alone).
pub const MAX_CELLS: usize = 1 << 17;

/// The family a material belongs to: cells of one family that touch make up
/// one object. `None` for the ground, water and air. Materials registered
/// by a game are each a family of their own.
pub fn family(m: MaterialId) -> Option<u16> {
    Some(match m {
        AIR | WATER | STONE | DIRT | GRASS | SAND | GRAVEL | PATH | MOSS => return None,
        LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE | HEARTWOOD | POST | BEAM_X | BEAM_Z => 1,
        LEAVES | LEAVES_PINK | LEAVES_COPPER | LEAVES_PINE | LEAVES_BIRCH | LEAVES_AUTUMN | LEAVES_WILLOW | LEAVES_LIME | BERRY => 2,
        STEM | FLOWER_YELLOW | FLOWER_PURPLE | FLOWER_CYAN | FLOWER_PINK | FLOWER_CENTRE | FLOWER_WHITE | FLOWER_RED | FLOWER_BLUE | FLOWER_DARK
        | FLOWER_ORANGE => 3,
        MUSHROOM_CAP | MUSHROOM_STEM => 4,
        REED | CATTAIL => 5,
        _ if crate::material::blocks_ray(m) => 0x100 + m,
        _ => return None,
    })
}

/// A short name for the family, for messages ("flower", "wood").
pub fn family_name(m: MaterialId) -> &'static str {
    match family(m) {
        Some(1) => "wood",
        Some(2) => "foliage",
        Some(3) => "flower",
        Some(4) => "mushroom",
        Some(5) => "reeds",
        Some(_) => "object",
        None => "ground",
    }
}

const NEIGH: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];

/// A search for the object holding one cell that can run a little at a
/// time ([`ObjectSearch::run`]), so a large object never stalls a frame.
pub struct ObjectSearch {
    fam: Option<u16>,
    seen: FastMap<IVec3, MaterialId>,
    stack: Vec<IVec3>,
    max: usize,
    too_big: bool,
}

impl ObjectSearch {
    /// Start at cell `at`; give up past `max` cells.
    pub fn new(world: &World, at: IVec3, max: usize) -> Self {
        let m = world.material(at);
        let fam = family(m);
        let mut seen = FastMap::default();
        let mut stack = vec![];
        if fam.is_some() {
            seen.insert(at, m);
            stack.push(at);
        }
        Self { fam, seen, stack, max, too_big: false }
    }

    /// Search on for at most about `budget` cells; true once finished.
    pub fn run(&mut self, world: &World, budget: usize) -> bool {
        let Some(fam) = self.fam else { return true };
        let mut n = 0;
        while let Some(p) = self.stack.pop() {
            for d in NEIGH {
                let q = p + d;
                if self.seen.contains_key(&q) {
                    continue;
                }
                let m = world.material(q);
                if family(m) == Some(fam) {
                    if self.seen.len() >= self.max {
                        self.too_big = true;
                        self.stack.clear();
                        return true;
                    }
                    self.seen.insert(q, m);
                    self.stack.push(q);
                }
            }
            n += 1;
            if n >= budget {
                return self.stack.is_empty();
            }
        }
        true
    }

    /// Finished (whatever the outcome).
    pub fn done(&self) -> bool {
        self.stack.is_empty()
    }

    /// Whether cell `c` was found to be part of the object so far.
    pub fn contains(&self, c: IVec3) -> bool {
        self.seen.contains_key(&c)
    }

    /// The object, once finished: (cell, material) in storage order (z,
    /// then y, then x); `None` when the cell was not part of an object, the
    /// object was larger than allowed or the search is not finished.
    pub fn cells(&self) -> Option<Vec<(IVec3, MaterialId)>> {
        if self.fam.is_none() || self.too_big || !self.done() {
            return None;
        }
        let mut cells: Vec<(IVec3, MaterialId)> = self.seen.iter().map(|(p, m)| (*p, *m)).collect();
        cells.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
        Some(cells)
    }
}

/// The object that holds cell `at`, as (cell, material) in storage order (z,
/// then y, then x); `None` when `at` is not part of an object or the object
/// has more than `max` cells.
pub fn object_at(world: &World, at: IVec3, max: usize) -> Option<Vec<(IVec3, MaterialId)>> {
    let mut s = ObjectSearch::new(world, at, max);
    s.run(world, usize::MAX);
    s.cells()
}

/// Mass of a set of cells, kg.
pub fn mass_kg(cells: &[(IVec3, MaterialId)]) -> f32 {
    let v = crate::body::cell_m().powi(3);
    cells.iter().map(|c| crate::body::density(c.1) * v).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::EditShape;

    #[test]
    fn an_object_is_its_family_and_stops_at_the_ground() {
        let mut w = World::with_chunks(IVec3::splat(2));
        w.fill_box(IVec3::new(0, 0, 0), IVec3::new(64, 10, 64), DIRT);
        // a flower: stem, petals and centre on the dirt, a log lying beside it
        let (_, _) = w.apply_edit(1, EditShape::Box { min: IVec3::new(10, 10, 10), max: IVec3::new(11, 16, 11) }, STEM);
        let (_, _) = w.apply_edit(2, EditShape::Box { min: IVec3::new(9, 16, 9), max: IVec3::new(12, 17, 12) }, FLOWER_RED);
        let (_, _) = w.apply_edit(3, EditShape::Cell(IVec3::new(10, 17, 10)), FLOWER_DARK);
        let (_, _) = w.apply_edit(4, EditShape::Box { min: IVec3::new(11, 10, 20), max: IVec3::new(30, 13, 23) }, LOG);
        // touching the stem
        let (_, _) = w.apply_edit(5, EditShape::Box { min: IVec3::new(11, 10, 10), max: IVec3::new(12, 12, 20) }, LOG);
        let flower = object_at(&w, IVec3::new(10, 12, 10), MAX_CELLS).unwrap();
        assert_eq!(flower.len(), 6 + 9 + 1);
        assert!(flower.windows(2).all(|p| (p[0].0.z, p[0].0.y, p[0].0.x) < (p[1].0.z, p[1].0.y, p[1].0.x)));
        let log = object_at(&w, IVec3::new(20, 11, 21), MAX_CELLS).unwrap();
        assert_eq!(log.len(), 19 * 3 * 3 + 2 * 10);
        assert!(log.iter().all(|c| c.1 == LOG));
        assert!(object_at(&w, IVec3::new(5, 5, 5), MAX_CELLS).is_none(), "ground is not an object");
        assert!(object_at(&w, IVec3::new(20, 11, 21), 100).is_none(), "too big");
        assert!(mass_kg(&flower) > 0.0);
    }

    #[test]
    fn a_search_in_steps_finds_the_same() {
        let mut w = World::with_chunks(IVec3::splat(2));
        w.fill_box(IVec3::new(0, 0, 0), IVec3::new(64, 10, 64), DIRT);
        let (_, _) = w.apply_edit(1, EditShape::Box { min: IVec3::new(5, 10, 5), max: IVec3::new(40, 14, 9) }, LOG);
        let whole = object_at(&w, IVec3::new(6, 11, 6), MAX_CELLS).unwrap();
        let mut s = ObjectSearch::new(&w, IVec3::new(6, 11, 6), MAX_CELLS);
        let mut rounds = 0;
        while !s.run(&w, 50) {
            assert!(s.cells().is_none());
            rounds += 1;
        }
        assert!(rounds > 5);
        assert_eq!(s.cells().unwrap(), whole);
        assert!(s.contains(IVec3::new(39, 13, 8)) && !s.contains(IVec3::new(39, 9, 8)));
    }
}
