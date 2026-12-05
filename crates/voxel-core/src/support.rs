//! P07 (core part) — support / detachment and a temporary kinematic fall.
//!
//! * Face-sharing solid cells are connected; edge/corner contact is not a bond.
//! * Anchors: the world floor (y == `anchor_y`) and any unloaded neighbour
//!   (unknown support ⇒ keep the part fixed, per the plan).
//! * Search is a depth-first walk that tries "down" first, so a supported
//!   cell usually proves support in ~height steps instead of flooding terrain.
//! * Detached parts become rigid bodies: see [`crate::body`] and [`crate::physics`].

pub use crate::fasthash::CellHasher;
use crate::material::blocks_ray;
use crate::world::{Brick, MaterialId, World, BRICK};
use glam::IVec3;
use std::hash::BuildHasherDefault;

pub type HashSet<T> = std::collections::HashSet<T, BuildHasherDefault<CellHasher>>;

/// Columns already shown to end in a gap: (x, z) → (gap y, top y); every cell
/// in `gap+1 ..= top` sits on the same solid run, so its column fails too.
pub type ColumnMemo = std::collections::HashMap<(i32, i32), (i32, i32), BuildHasherDefault<CellHasher>>;

/// Exact shortcut: is the straight column below `p` solid down to the floor
/// (or into unloaded space)? A vertical run of solid cells is face-connected,
/// so this proves `p` anchored. Uniform solid bricks are skipped whole.
fn column_anchored(world: &World, p: IVec3, anchor_y: i32, memo: &mut ColumnMemo) -> bool {
    if let Some(&(gap, top)) = memo.get(&(p.x, p.z)) {
        if p.y > gap && p.y <= top {
            return false;
        }
    }
    let mut y = p.y;
    let fail = |memo: &mut ColumnMemo, gap: i32| {
        let e = memo.entry((p.x, p.z)).or_insert((gap, p.y));
        if e.0 == gap {
            e.1 = e.1.max(p.y);
        } else {
            *e = (gap, p.y);
        }
        false
    };
    loop {
        if y <= anchor_y {
            return true;
        }
        let q = IVec3::new(p.x, y, p.z);
        let gb = q.div_euclid(IVec3::splat(BRICK));
        match world.brick(gb) {
            None => return true,
            Some(Brick::Empty) => return fail(memo, y),
            Some(Brick::Uniform(m)) => {
                if !blocks_ray(*m) {
                    return fail(memo, y);
                }
                y = gb.y * BRICK - 1;
            }
            Some(b) => {
                let l = q - gb * BRICK;
                if !blocks_ray(b.get((l.x + l.y * BRICK + l.z * BRICK * BRICK) as usize)) {
                    return fail(memo, y);
                }
                y -= 1;
            }
        }
    }
}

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
    component_cached(world, start, anchor_y, budget, &mut HashSet::default(), &mut ColumnMemo::default())
}

/// Like [`component`], but reuses and extends a set of cells already proven
/// to be anchored (or given up on: over budget), so many seeds from one edit
/// share the work.
pub fn component_cached(world: &World, start: IVec3, anchor_y: i32, budget: usize, anchored: &mut HashSet<IVec3>, memo: &mut ColumnMemo) -> Support {
    if anchored.contains(&start) {
        return Support::Anchored;
    }
    if !is_bonding(world.material(start)) {
        return Support::Detached(vec![]);
    }
    let mut seen: HashSet<IVec3> = HashSet::default();
    let mut stack = vec![start];
    seen.insert(start);
    while let Some(p) = stack.pop() {
        if p.y <= anchor_y || column_anchored(world, p, anchor_y, memo) {
            anchored.extend(seen);
            return Support::Anchored;
        }
        if seen.len() > budget {
            // Over budget counts as supported; remember the cells so other
            // seeds on the same part stop at once instead of walking it again.
            anchored.extend(seen);
            return Support::BudgetExceeded;
        }
        // push in reverse so that NEIGH[0] (down) is popped first
        for d in NEIGH.iter().rev() {
            let q = p + *d;
            if seen.contains(&q) {
                continue;
            }
            let v = world.get(q);
            if v == crate::world::Voxel::Unloaded || anchored.contains(&q) {
                anchored.extend(seen);
                return Support::Anchored;
            }
            if matches!(v, crate::world::Voxel::Solid(m) if is_bonding(m)) {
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
pub fn detached_after_removal(world: &World, removed: &[IVec3], anchor_y: i32, budget: usize, budget_hits: &mut u64) -> Vec<Vec<IVec3>> {
    let mut out: Vec<Vec<IVec3>> = vec![];
    let mut claimed: HashSet<IVec3> = HashSet::default();
    let mut anchored: HashSet<IVec3> = HashSet::default();
    let mut memo = ColumnMemo::default();
    // interior cells of a big removal only border other removed cells
    let gone: HashSet<IVec3> = removed.iter().copied().collect();
    for &r in removed {
        for d in NEIGH {
            let s = r + d;
            if gone.contains(&s) || claimed.contains(&s) || anchored.contains(&s) || !is_bonding(world.material(s)) {
                continue;
            }
            match component_cached(world, s, anchor_y, budget, &mut anchored, &mut memo) {
                Support::Detached(cells) => {
                    claimed.extend(cells.iter().copied());
                    if !cells.is_empty() {
                        out.push(cells);
                    }
                }
                Support::BudgetExceeded => *budget_hits += 1,
                Support::Anchored => {}
            }
        }
    }
    out
}

/// Components containing any of `seeds` (e.g. freshly placed cells) that have no support.
pub fn detached_from_seeds(world: &World, seeds: &[IVec3], anchor_y: i32, budget: usize, budget_hits: &mut u64) -> Vec<Vec<IVec3>> {
    let mut out = vec![];
    let mut claimed: HashSet<IVec3> = HashSet::default();
    let mut anchored: HashSet<IVec3> = HashSet::default();
    let mut memo = ColumnMemo::default();
    for &s in seeds {
        if claimed.contains(&s) || anchored.contains(&s) || !is_bonding(world.material(s)) {
            continue;
        }
        match component_cached(world, s, anchor_y, budget, &mut anchored, &mut memo) {
            Support::Detached(cells) => {
                claimed.extend(cells.iter().copied());
                if !cells.is_empty() {
                    out.push(cells);
                }
            }
            Support::BudgetExceeded => *budget_hits += 1,
            Support::Anchored => {}
        }
    }
    out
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
        assert!(detached_after_removal(&w, &removed, 0, 100_000, &mut 0).is_empty());
        let (_, cs) = w.apply_edit(6, EditShape::Box { min: IVec3::new(40, 8, 10), max: IVec3::new(42, 9, 12) }, AIR);
        let removed: Vec<IVec3> = cs.cells.iter().map(|c| c.0).collect();
        let parts = detached_after_removal(&w, &removed, 0, 100_000, &mut 0);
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
        w.apply_edit(3, EditShape::Box { min: IVec3::new(22, 10, 22), max: IVec3::new(25, 13, 25) }, crate::material::ids::BRICK);
        match component(&w, IVec3::new(23, 11, 23), 0, 10_000) {
            Support::Detached(c) => assert_eq!(c.len(), 27),
            other => panic!("expected detached, got {other:?}"),
        }
    }
}
