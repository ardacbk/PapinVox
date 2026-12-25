//! Trunks cut all the way through: the cross-section on either side of the
//! cut, from which it is weighed what still holds the part (see
//! `support/bond.rs`).

use super::bricks::{flood_across, plane, smear, spill, CellSet, WAYS};
use crate::bits::{and, any, count, less, or, Bits, NONE};
use crate::fasthash::FastMap;
use crate::world::{MaterialId, World, BRICK};
use glam::IVec3;

/// A trunk cut all the way through: its cross-section on either side of the
/// cut, by the brick, the axis it was cut across and the direction of the
/// blow.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Felled {
    pub(crate) sides: [Vec<(IVec3, Bits)>; 2],
    pub(crate) axis: usize,
    pub dir: IVec3,
    /// The stroke that did it.
    pub op: u64,
}

/// The last blow takes out a sliver of a notch cut before: the trunk is whole
/// again so many bricks further on at most.
const NOTCH: i32 = 6;

impl Felled {
    /// The two faces of a cut across `axis` that took out `removed` (runs).
    pub fn new(world: &World, removed: &[(IVec3, u32)], axis: usize, dir: IVec3, op: u64) -> Self {
        let gone = CellSet::of_runs(removed);
        let face = |d: IVec3| -> Vec<(IVec3, Bits)> {
            let way = WAYS.iter().position(|&w| w == d).expect("a way along an axis");
            let face = gone.beside(way).sorted();
            // the planes from the one that touches the cut with its last cell
            let ends = face.iter().map(|(b, cells)| {
                let (lo, hi) = crate::bits::span(cells);
                (b * BRICK + if d[axis] > 0 { hi } else { lo })[axis] * d[axis]
            });
            let Some(first) = ends.max().map(|end| end * d[axis]) else { return vec![] };
            // and on from there, one in every layer of bricks
            let layers = (0..=NOTCH).map(|k| (first >> 3) + k * d[axis]);
            let columns = columns(&face, axis);
            let seeds = layers.clone().flat_map(|layer| {
                let cut = |(at, cells): (&[i32; 3], &Bits)| {
                    let mut at = IVec3::from(*at);
                    at[axis] = layer;
                    (at, and(cells, &plane(axis, first & 7)))
                };
                columns.iter().map(cut).collect::<Vec<_>>()
            });
            let found = sections(world, seeds.collect(), axis);
            let all: Vec<Vec<_>> = layers.map(|layer| found.iter().filter(|s| s.0[axis] == layer).copied().collect()).collect();
            let most = all.iter().map(size).max().unwrap_or(0);
            all.into_iter().find(|s| 10 * size(s) >= 9 * most).unwrap_or_default()
        };
        Self { sides: [face(IVec3::AXES[axis]), face(-IVec3::AXES[axis])], axis, dir, op }
    }

    /// Is side `i` the part over the cut, as opposed to the stump?
    pub fn over(&self, i: usize) -> bool {
        let height = |side: usize| {
            let (sum, n) = cells_of(&self.sides[side]).fold((0, 0), |(sum, n), c| (sum + i64::from(c.y), n + 1));
            sum as f32 / n.max(1) as f32
        };
        !self.sides[i].is_empty() && (self.sides[1 - i].is_empty() || height(i) > height(1 - i) + 1.0)
    }

    /// Do both cuts go through one trunk, in the same place?
    pub(super) fn same(&self, other: &Self) -> bool {
        let all = |f: &Self| f.sides.concat();
        let (a, b) = (all(self), all(other));
        let along = |side: &[(IVec3, Bits)]| side.iter().map(|s| s.0[self.axis]).fold((i32::MAX, i32::MIN), |(lo, hi), at| (lo.min(at), hi.max(at)));
        let ((a0, a1), (b0, b1)) = (along(&a), along(&b));
        let (a, b) = (columns(&a, self.axis), columns(&b, self.axis));
        self.axis == other.axis && a0 <= b1 && b0 <= a1 && a.iter().any(|(at, cells)| b.get(at).is_some_and(|other| any(&and(cells, other))))
    }
}

fn size(side: &Vec<(IVec3, Bits)>) -> usize {
    side.iter().map(|(_, cells)| count(cells)).sum()
}

pub(super) fn cells_of(side: &[(IVec3, Bits)]) -> impl Iterator<Item = IVec3> + '_ {
    side.iter().flat_map(|&(b, cells)| crate::bits::cells(cells).map(move |c| b * BRICK + c))
}

/// The columns along `axis` that these cells are in, by the bricks at 0.
fn columns(of: &[(IVec3, Bits)], axis: usize) -> std::collections::BTreeMap<[i32; 3], Bits> {
    let mut all = std::collections::BTreeMap::new();
    for (b, cells) in of {
        let mut at = *b;
        at[axis] = 0;
        let column = all.entry(at.to_array()).or_insert(NONE);
        *column = or(column, &smear(cells, axis));
    }
    all
}

/// The wood that `seeds` are of or joined to in their planes across `axis`
/// (trunks up to 3 m), by the brick.
fn sections(world: &World, seeds: Vec<(IVec3, Bits)>, axis: usize) -> Vec<(IVec3, Bits)> {
    let mut found = CellSet::default();
    let mut woods: FastMap<IVec3, Bits> = FastMap::default();
    let mut open = seeds;
    let Some(&(first, _)) = open.first() else { return vec![] };
    while let Some((b, from)) = open.pop() {
        let wood = woods.entry(b).or_insert_with(|| world.brick(b).map_or(NONE, |brick| brick.bits_where(&wood)));
        let joined = flood_across(&from, &less(wood, &found.of(b)), axis);
        if !any(&joined) {
            continue;
        }
        found.add(b, &joined);
        for (way, d) in WAYS.into_iter().enumerate() {
            let over = spill(&joined, way);
            if d[axis] == 0 && any(&over) && (b + d - first).abs().max_element() <= 15 {
                open.push((b + d, over));
            }
        }
    }
    found.sorted()
}

/// The wood of a tree, as opposed to posts and planks.
pub(super) fn wood(m: MaterialId) -> bool {
    use crate::material::ids::{BEAM_X, BEAM_Z, PLANKS, POST};
    crate::field::timber(m) && !matches!(m, PLANKS | POST | BEAM_X | BEAM_Z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{DIRT, LEAVES, LOG};
    use crate::support::SupportJob;
    use crate::world::AIR;

    /// Two trunks of 6 x 6 cells, 14 cells apart, their tops joined by a
    /// branch `thick` cells square. The first is cut at height 10.
    fn cut(thick: i32) -> Vec<Vec<(IVec3, MaterialId)>> {
        let mut w = World::with_chunks(IVec3::new(2, 2, 1));
        w.fill_box(IVec3::ZERO, IVec3::new(64, 4, 32), DIRT);
        w.fill_box(IVec3::new(10, 4, 10), IVec3::new(16, 40, 16), LOG);
        w.fill_box(IVec3::new(30, 4, 10), IVec3::new(36, 40, 16), LOG);
        w.fill_box(IVec3::new(16, 30, 10), IVec3::new(30, 30 + thick, 10 + thick), LOG);
        w.fill_box(IVec3::new(9, 40, 9), IVec3::new(17, 46, 17), LEAVES);
        let gap = EditBox(IVec3::new(10, 10, 10), IVec3::new(16, 12, 16));
        w.fill_box(gap.0, gap.1, AIR);
        let removed: Vec<(IVec3, u32)> = (gap.0.z..gap.1.z).flat_map(|z| (gap.0.y..gap.1.y).map(move |y| (IVec3::new(10, y, z), 6))).collect();
        let mut job = SupportJob::new(removed.clone(), vec![]);
        job.felled = vec![Felled::new(&w, &removed, 1, IVec3::X * 64, 1)];
        let mut small = SupportJob::new(removed, vec![]);
        small.felled = job.felled.clone();
        while !job.done() {
            job.run(&w, 1_000_000);
        }
        // the same in small steps, as it is spread over ticks
        while !small.done() {
            small.run(&w, 3);
        }
        let parts = |mut job: SupportJob| job.take_parts().iter().map(|p| p.cells(&w)).collect::<Vec<_>>();
        let all = parts(job);
        assert_eq!(all, parts(small));
        all
    }

    struct EditBox(IVec3, IVec3);

    #[test]
    fn a_cut_tree_tears_off_the_branch_of_its_neighbour() {
        let parts = cut(2);
        assert_eq!(parts.len(), 1, "the tree came loose");
        let p = &parts[0];
        assert!(p.iter().all(|(c, _)| c.x < 30 && c.y >= 12), "the neighbour and the stump stay whole");
        assert_eq!(p.iter().filter(|(c, m)| *m == LOG && c.x < 16).count(), 6 * 6 * 28);
        assert_eq!(p.iter().filter(|(_, m)| *m == LEAVES).count(), 8 * 8 * 6, "its leaves go along");
    }

    #[test]
    fn stems_grown_together_are_shared_out() {
        let parts = cut(6);
        assert_eq!(parts.len(), 1, "the cut stem comes down all the same");
        let logs = |lo: i32, hi: i32| parts[0].iter().filter(|(c, m)| *m == LOG && (lo..hi).contains(&c.x)).count();
        assert_eq!(logs(0, 16), 6 * 6 * 28, "all of it");
        assert_eq!(logs(30, 64), 0, "the other one stands");
        assert!(parts[0].iter().all(|(c, _)| c.y >= 12), "and so does the stump");
    }

    /// Two trees whose crowns have grown into each other, cut one soon after
    /// the other: the second blow joins the search the first began, and both
    /// come down.
    #[test]
    fn trees_cut_soon_after_each_other_both_fall() {
        use crate::scene::dm;
        use crate::sim::{Command, Sim};
        use crate::world::EditShape;
        for wait in [0, 1, 2, 5] {
            let mut w = World::with_chunks(dm(4, 6, 4));
            w.fill_box(IVec3::ZERO, dm(128, 8, 128), crate::material::ids::STONE);
            for x in [40, 70] {
                w.fill_box(dm(x, 8, 60), dm(x + 4, 110, 64), LOG);
            }
            w.fill_box(dm(30, 90, 50), dm(84, 112, 74), LEAVES);
            for x in [40, 70] {
                w.fill_box(dm(x, 8, 60), dm(x + 4, 110, 64), LOG);
            }
            let mut sim = Sim::new(w);
            let cut = |op_id, x: i32| Command::Edit { op_id, shape: EditShape::Box { min: dm(x - 1, 14, 59), max: dm(x + 5, 16, 65) }, material: AIR };
            sim.submit(cut(1, 40));
            for _ in 0..wait {
                sim.step();
            }
            sim.submit(cut(2, 70));
            for _ in 0..60 {
                sim.step();
            }
            for x in [40, 70] {
                assert_eq!(sim.world.material(dm(x + 2, 60, 62)), AIR, "the tree at {x} stands, cut {wait} ticks apart");
                assert_eq!(sim.world.material(dm(x + 2, 10, 62)), LOG, "its stump stays");
            }
            let wood: u64 = sim.bodies.iter().filter_map(|b| b.material_counts().get(&LOG).copied()).sum();
            assert!(wood > 2 * dm(4, 90, 4).as_u64vec3().element_product(), "{wood} cells of wood came down");
        }
    }
}
