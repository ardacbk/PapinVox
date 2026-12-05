//! P07 (core part) — support / detachment and a temporary kinematic fall.
//!
//! * Face-sharing solid cells are connected; edge/corner contact is not a bond.
//! * Anchors: the world floor (y == `anchor_y`) and any unloaded neighbour
//!   (unknown support ⇒ keep the part fixed, per the plan).
//! * Search is a depth-first walk that tries "down" first, so a supported
//!   cell usually proves support in ~height steps instead of flooding terrain.
//! * [`FallingBody`] is a stand-in until Rapier (P06): it moves the cluster
//!   down through the world grid, conserving every cell and displacing water
//!   without destroying it. No rotation.

use crate::material::blocks_ray;
use crate::world::{MaterialId, World};
use glam::IVec3;
use std::collections::{HashMap, HashSet};

const NEIGH: [IVec3; 6] = [
    IVec3::new(0, -1, 0), // down first
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
    IVec3::new(0, 1, 0),
];

#[derive(Debug, Clone, PartialEq)]
pub enum Support {
    Anchored,
    /// Detached component (cells sorted for determinism).
    Detached(Vec<IVec3>),
    /// Work budget exhausted: treated as supported, retried later.
    BudgetExceeded,
}

pub fn is_bonding(m: MaterialId) -> bool {
    blocks_ray(m)
}

/// Explore the component containing `start`.
pub fn component(world: &World, start: IVec3, anchor_y: i32, budget: usize) -> Support {
    component_cached(world, start, anchor_y, budget, &mut HashSet::new())
}

/// Like [`component`], but reuses and extends a set of cells already proven
/// to be anchored, so many seeds from one edit share the work.
pub fn component_cached(world: &World, start: IVec3, anchor_y: i32, budget: usize, anchored: &mut HashSet<IVec3>) -> Support {
    if anchored.contains(&start) {
        return Support::Anchored;
    }
    if !is_bonding(world.material(start)) {
        return Support::Detached(vec![]);
    }
    let mut seen: HashSet<IVec3> = HashSet::new();
    let mut stack = vec![start];
    seen.insert(start);
    while let Some(p) = stack.pop() {
        if p.y <= anchor_y {
            anchored.extend(seen);
            return Support::Anchored;
        }
        if seen.len() > budget {
            return Support::BudgetExceeded;
        }
        // push in reverse so that NEIGH[0] (down) is popped first
        for d in NEIGH.iter().rev() {
            let q = p + *d;
            if seen.contains(&q) {
                continue;
            }
            if !world.is_loaded(q) || anchored.contains(&q) {
                anchored.extend(seen);
                return Support::Anchored;
            }
            if is_bonding(world.material(q)) {
                seen.insert(q);
                stack.push(q);
            }
        }
    }
    let mut v: Vec<IVec3> = seen.into_iter().collect();
    v.sort_by_key(|p| (p.y, p.z, p.x));
    Support::Detached(v)
}

/// After cells were removed, find components that lost their support.
/// `removed` are the cells that became non-solid.
pub fn detached_after_removal(world: &World, removed: &[IVec3], anchor_y: i32, budget: usize) -> Vec<Vec<IVec3>> {
    let mut out: Vec<Vec<IVec3>> = vec![];
    let mut claimed: HashSet<IVec3> = HashSet::new();
    let mut anchored: HashSet<IVec3> = HashSet::new();
    for &r in removed {
        for d in NEIGH {
            let s = r + d;
            if claimed.contains(&s) || anchored.contains(&s) || !is_bonding(world.material(s)) {
                continue;
            }
            if let Support::Detached(cells) = component_cached(world, s, anchor_y, budget, &mut anchored) {
                claimed.extend(cells.iter().copied());
                if !cells.is_empty() {
                    out.push(cells);
                }
            }
        }
    }
    out
}

/// Components containing any of `seeds` (e.g. freshly placed cells) that have no support.
pub fn detached_from_seeds(world: &World, seeds: &[IVec3], anchor_y: i32, budget: usize) -> Vec<Vec<IVec3>> {
    let mut out = vec![];
    let mut claimed: HashSet<IVec3> = HashSet::new();
    let mut anchored: HashSet<IVec3> = HashSet::new();
    for &s in seeds {
        if claimed.contains(&s) || anchored.contains(&s) || !is_bonding(world.material(s)) {
            continue;
        }
        if let Support::Detached(cells) = component_cached(world, s, anchor_y, budget, &mut anchored) {
            claimed.extend(cells.iter().copied());
            if !cells.is_empty() {
                out.push(cells);
            }
        }
    }
    out
}

/// A detached cluster that falls straight down, one grid cell at a time.
/// Each one-cell move swaps, per (x, z) column, the material the body newly
/// covers (air or water) into the cell it vacates — so water is displaced
/// upward and every cell is conserved exactly.
#[derive(Debug, Clone)]
pub struct FallingBody {
    pub id: u64,
    /// Current world cells and their materials.
    pub cells: Vec<(IVec3, MaterialId)>,
    /// cells/s (downward positive)
    pub vel: f32,
    pub acc_dist: f32,
    pub landed: bool,
    pub distance_fallen: i32,
}

pub const GRAVITY_CELLS: f32 = 98.1; // 9.81 m/s² at 10 cm cells
pub const MAX_CELLS_PER_TICK: i32 = 4;

impl FallingBody {
    pub fn new(id: u64, world: &World, cells: &[IVec3]) -> Self {
        Self { id, cells: cells.iter().map(|&p| (p, world.material(p))).collect(), vel: 0.0, acc_dist: 0.0, landed: false, distance_fallen: 0 }
    }

    pub fn mass_kg(&self, densities: &HashMap<MaterialId, f32>) -> f32 {
        let cell_m3 = 0.001; // (0.1 m)³
        self.cells.iter().map(|(_, m)| densities.get(m).copied().unwrap_or(1000.0) * cell_m3).sum()
    }

    fn try_move_down(&mut self, world: &mut World) -> Option<crate::world::ChangeSet> {
        let own: HashSet<IVec3> = self.cells.iter().map(|c| c.0).collect();
        let blocked = self.cells.iter().any(|&(p, _)| {
            let q = p - IVec3::Y;
            !own.contains(&q) && (!world.is_loaded(q) || blocks_ray(world.material(q)))
        });
        if blocked {
            self.landed = true;
            return None;
        }
        let new_pos: HashSet<IVec3> = own.iter().map(|&p| p - IVec3::Y).collect();
        let mut cols: std::collections::BTreeMap<(i32, i32), (Vec<i32>, Vec<i32>)> = Default::default();
        for &p in &new_pos {
            if !own.contains(&p) {
                cols.entry((p.x, p.z)).or_default().0.push(p.y); // newly covered
            }
        }
        for &p in &own {
            if !new_pos.contains(&p) {
                cols.entry((p.x, p.z)).or_default().1.push(p.y); // vacated
            }
        }
        let mut writes: Vec<(IVec3, MaterialId)> = vec![];
        for (&(x, z), (cov, vac)) in cols.iter_mut() {
            cov.sort();
            vac.sort();
            debug_assert_eq!(cov.len(), vac.len());
            for (&cy, &vy) in cov.iter().zip(vac.iter()) {
                writes.push((IVec3::new(x, vy, z), world.material(IVec3::new(x, cy, z))));
            }
        }
        for (p, _) in self.cells.iter_mut() {
            *p -= IVec3::Y;
        }
        writes.extend(self.cells.iter().copied());
        self.distance_fallen += 1;
        Some(world.write_cells(&writes))
    }

    /// Advance one fixed tick; returns the world changes made.
    pub fn step(&mut self, world: &mut World, dt: f32) -> Vec<crate::world::ChangeSet> {
        let mut out = vec![];
        if self.landed {
            return out;
        }
        self.vel += GRAVITY_CELLS * dt;
        self.acc_dist += self.vel * dt;
        let mut moves = 0;
        while self.acc_dist >= 1.0 && moves < MAX_CELLS_PER_TICK {
            match self.try_move_down(world) {
                Some(cs) => out.push(cs),
                None => break,
            }
            self.acc_dist -= 1.0;
            moves += 1;
        }
        if moves == MAX_CELLS_PER_TICK {
            self.acc_dist = self.acc_dist.min(1.0);
        }
        if self.landed {
            self.vel = 0.0;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::*;
    use crate::world::EditShape;

    fn world() -> World {
        let mut w = World::new();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..3 {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        // ground slab at y 0..4
        w.apply_edit(1, EditShape::Box { min: IVec3::new(0, 0, 0), max: IVec3::new(96, 4, 64) }, STONE);
        w
    }

    /// P07-T01: two-support beam: cut one → fixed; cut both → one moving component.
    #[test]
    fn two_anchor_beam() {
        let mut w = world();
        // posts at x=10 and x=40, beam across at y=20
        w.apply_edit(2, EditShape::Box { min: IVec3::new(10, 4, 10), max: IVec3::new(12, 20, 12) }, LOG);
        w.apply_edit(3, EditShape::Box { min: IVec3::new(40, 4, 10), max: IVec3::new(42, 20, 12) }, LOG);
        w.apply_edit(4, EditShape::Box { min: IVec3::new(8, 20, 10), max: IVec3::new(44, 22, 12) }, PLANKS);
        let (_, cs) = w.apply_edit(5, EditShape::Box { min: IVec3::new(10, 8, 10), max: IVec3::new(12, 9, 12) }, AIR);
        let removed: Vec<IVec3> = cs.cells.iter().map(|c| c.0).collect();
        assert!(detached_after_removal(&w, &removed, 0, 100_000).is_empty());
        let (_, cs) = w.apply_edit(6, EditShape::Box { min: IVec3::new(40, 8, 10), max: IVec3::new(42, 9, 12) }, AIR);
        let removed: Vec<IVec3> = cs.cells.iter().map(|c| c.0).collect();
        let parts = detached_after_removal(&w, &removed, 0, 100_000);
        assert_eq!(parts.len(), 1, "beam + upper post stubs form one component");
        // beam 36*2*2 + two post stubs 2*2*11
        assert_eq!(parts[0].len(), 36 * 2 * 2 + 2 * (2 * 2 * 11));
    }

    /// Corner-only contact is not a bond.
    #[test]
    fn corner_contact_is_not_support() {
        let mut w = world();
        w.apply_edit(2, EditShape::Box { min: IVec3::new(20, 4, 20), max: IVec3::new(22, 10, 22) }, STONE);
        // a cube touching the pillar's top only along an edge/corner
        w.apply_edit(3, EditShape::Box { min: IVec3::new(22, 10, 22), max: IVec3::new(25, 13, 25) }, BRICK);
        match component(&w, IVec3::new(23, 11, 23), 0, 10_000) {
            Support::Detached(c) => assert_eq!(c.len(), 27),
            other => panic!("expected detached, got {other:?}"),
        }
    }

    /// P07-T03 + fall: cell balance is exact per material and water is displaced, not lost.
    #[test]
    fn fall_conserves_cells_and_water() {
        let mut w = world();
        w.apply_edit(2, EditShape::Box { min: IVec3::new(30, 4, 30), max: IVec3::new(50, 8, 50) }, WATER);
        w.apply_edit(3, EditShape::Box { min: IVec3::new(36, 30, 36), max: IVec3::new(42, 33, 42) }, PLANKS);
        let before = w.material_counts();
        let cells = match component(&w, IVec3::new(37, 31, 37), 0, 10_000) {
            Support::Detached(c) => c,
            o => panic!("{o:?}"),
        };
        let mut body = FallingBody::new(1, &w, &cells);
        for _ in 0..600 {
            body.step(&mut w, 1.0 / 60.0);
        }
        assert!(body.landed);
        // lands on the stone floor (y=4), sinking through water
        let min_y = body.cells.iter().map(|c| c.0.y).min().unwrap();
        assert_eq!(min_y, 4);
        let after = w.material_counts();
        assert_eq!(before.get(&PLANKS), after.get(&PLANKS));
        assert_eq!(before.get(&STONE), after.get(&STONE));
        // water displaced, total conserved
        assert_eq!(before.get(&WATER), after.get(&WATER));
    }
}
