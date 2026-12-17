//! Small trees for planting. All species fit a single clipboard stamp even
//! at eight cells per decimetre. Branches meet their canopy face to face.
use super::construction::TREES;
use super::*;
use ids::{AIR, *};
use papinvox_core::sim::Growth;

// Work on a five-centimetre lattice for stepped tips and knotty limbs.
// Each block is expanded without smoothing on the final voxel grid.
struct Sapling {
    plan: Prefab,
    dm: i32,
    trunk: MaterialId,
    leaf: MaterialId,
    accent: MaterialId,
    seed: i32,
}

impl Sapling {
    fn at(&self, p: [i32; 3]) -> IVec3 {
        (IVec3::from(p) + IVec3::new(8, 0, 8)) * self.dm
    }

    // A stepped, slightly flattened spray, flecked in clumps. Use square
    // patches of noise to avoid one-cell confetti around every silhouette.
    fn spray(&mut self, p: [i32; 3], size: [i32; 3]) {
        let base = self.at(p);
        let [a, b, c] = size.map(|v| v * self.dm);
        let salt = self.seed * 71 + p[0] * 11 + p[1] * 3 + p[2] * 7;
        for z in -c..=c {
            for x in -a..=a {
                let h = ((x.div_euclid(2) * 79) ^ (z.div_euclid(2) * 127) ^ salt).wrapping_mul(137);
                let d = (x * 64 / a).pow(2) + (z * 64 / c).pow(2);
                let outer = 4096 - ((h >> 3) & 7) * 118;
                if d > outer {
                    continue;
                }
                let rise = (b * (outer - d / 2) + 2048) / 4096;
                let drop = ((b + 1) / 2 + ((h >> 6) & 1)).min(b);
                let layer = if self.leaf == LEAVES_PINE { (d * b / 4096) / 2 } else { 0 };
                for y in -drop..rise.max(1) {
                    let q = base + IVec3::new(x, y - layer, z);
                    let top = y >= rise - 2;
                    let patch = ((h >> 5) ^ y.div_euclid(3).wrapping_mul(9)) & 15;
                    let accent = if self.leaf == LEAVES_PINK { (patch < 3 && top) || (patch == 7 && d > 1930) } else { patch < 4 && y <= 0 };
                    self.plan.set(q, if accent { self.accent } else { self.leaf });
                }
            }
        }
    }

    fn bough(&mut self, a: [i32; 3], b: [i32; 3], thick: bool) {
        let start = self.at(a);
        let delta = self.at(b) - start;
        let span = delta.abs().max_element().max(1);
        let mut prev = start;
        let width = if thick { 2 * self.dm } else { self.dm };
        let half = IVec3::new(width / 2, 0, width / 2);
        for j in 1..=span {
            let p = start + delta * j / span;
            self.plan.fill_box(prev.min(p) - half, prev.max(p) - half + IVec3::new(width, 1, width), self.trunk);
            prev = p;
        }
    }

    fn branching(&mut self, kind: usize) {
        let birch = kind == 2;
        let blossom = kind == 0;
        let mut forks = vec![];
        let lift = if birch { 3 } else { 0 };
        let width = if birch { 2 } else { 3 };
        // Unequal heights expose the shoulders of the limbs between tiers.
        for (i, [mut x, mut y, mut z]) in
            [[-5_i32, 16, 1_i32], [3, 15, 4], [2, 18, -4], [-2, 21, -4], [4, 22, 1], [-3, 24, 2], [0, 27, 0]].into_iter().enumerate()
        {
            if birch {
                x = x * 2 / 3;
                z = z * 2 / 3;
                y += if i < 4 { lift } else { 1 };
            }
            if blossom && i == 6 {
                y -= 1;
                x += 1;
            }
            let height = if blossom {
                2
            } else if birch {
                3
            } else {
                2 + (i as i32 + kind as i32) % 2
            };
            let tip = [x, y, z];
            self.spray(tip, [width, height, width]);
            let far = [(x + z.signum() * 2).clamp(-6, 5), y - 1, (z - x.signum() * 2).clamp(-6, 5)];
            self.spray(far, [2, 2, 2]);
            self.spray([x * 2 / 3, y + 2, z * 2 / 3], [2, 1, 2]);
            let joint = [x * 2 / 3, y - 3, z * 2 / 3];
            let root = [if birch { 0 } else { -1 }, (y - 6).max(10), 0];
            forks.push((root, joint, tip, far));
        }
        for (root, joint, tip, far) in forks {
            self.bough(root, joint, false);
            self.bough(joint, tip, false);
            self.bough(joint, far, false);
        }
        let curve = if birch { 0 } else { -1 };
        self.bough([0, 0, 0], [0, 8, 0], true);
        self.bough([0, 8, 0], [curve, 12, 0], true);
        self.bough([curve, 12, 0], [curve, 18, 0], true);
        self.bough([curve, 18, 0], [curve, 25, 0], false);
    }

    fn conifer(&mut self) {
        for (level, (y, w)) in [(12, 5), (16, 4), (19, 4), (22, 3), (25, 2), (27, 1)].into_iter().enumerate() {
            self.spray([0, y, 0], [w, 3, w]);
            for (x, z) in [(1, 0), (0, 1), (-1, 0), (0, -1)] {
                let off = if level % 2 == 0 { 1 } else { -1 };
                self.spray([x * w + z * off, y - 1, z * w - x * off], [2, 1, 2]);
            }
        }
        self.bough([0, 0, 0], [0, 17, 0], true);
        self.bough([0, 17, 0], [0, 27, 0], false);
    }

    fn finish(mut self, r: i32, turn: i32) -> Prefab {
        // A branch tip cropped by the plan bounds must not start a rain
        // of free-falling leaf cells. Keep only the rooted component.
        let step = r / self.dm;
        let mut grown = Prefab::new(self.plan.size * step);
        let mut stack = vec![self.at([0, 0, 0])];
        while let Some(at) = stack.pop() {
            let m = self.plan.get(at);
            if m == AIR {
                continue;
            }
            self.plan.set(at, AIR);
            let i = self.plan.size.x - 1;
            let p = match turn.rem_euclid(4) {
                0 => at,
                1 => IVec3::new(at.z, at.y, i - at.x),
                2 => IVec3::new(i - at.x, at.y, i - at.z),
                _ => IVec3::new(i - at.z, at.y, at.x),
            };
            grown.fill_box(p * step, (p + IVec3::ONE) * step, m);
            for dir in [IVec3::X, IVec3::Y, IVec3::Z] {
                stack.extend([at + dir, at - dir]);
            }
        }
        grown
    }
}

/// A sapling planted with [`Tool::Grove`], as [`Engine::take_plantings`]
/// reports it: enough to grow it ([`young_tree`], [`Engine::grow`],
/// [`Engine::grow_tree`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Planting {
    /// The stamp that planted it (in [`Engine::history`] until it grows).
    pub op_id: u64,
    /// The ground cell it stands on; its trunk rises from the cell above.
    pub ground: IVec3,
    /// Minimum corner of the planted shape (its footing included).
    pub at: IVec3,
    /// Species, an index into the planting list (blossom, spruce, birch,
    /// copper, lime).
    pub kind: usize,
    /// The size it was planted at ([`young_tree`]'s `size`).
    pub size: i32,
    /// Which way round it was turned.
    pub turn: i32,
}

/// The young tree [`Tool::Grove`] plants, without its footing: `size` is
/// cells per decimetre of its plan (the world's own resolution plants a
/// three-metre tree, half of it one half as tall), `turn` quarter turns.
/// Its trunk rises from the middle of its bottom.
pub fn young_tree(kind: usize, size: i32, turn: i32) -> Prefab {
    tree(kind.min(TREES.len() - 1), size.max(1), turn)
}

/// A tree growing up from a young one (see [`Engine::grow_tree`]).
pub(in crate::engine) struct Growing {
    kind: papinvox_core::flora::Grown,
    seed: u32,
    base: IVec3,
    /// The young tree it was, cleared with the first rows.
    from: Option<(IVec3, Arc<Prefab>)>,
    /// The next row to grow (`None`: from the roots).
    next: Option<i32>,
}

/// The grown tree a sapling of `kind` becomes ([`papinvox_core::flora::Grown`]).
fn grown_kind(kind: usize) -> papinvox_core::flora::Grown {
    papinvox_core::flora::Grown::ALL[kind.min(TREES.len() - 1)]
}

impl Engine {
    /// Plant saplings at `size` ([`young_tree`]) instead of as three-metre
    /// trees; `None` goes back to that.
    pub fn set_sapling_size(&mut self, size: Option<i32>) {
        self.field.sapling = size.map(|s| s.max(1));
    }

    /// The saplings planted since the last call.
    pub fn take_plantings(&mut self) -> Vec<Planting> {
        std::mem::take(&mut self.field.plantings)
    }

    /// The stamp `planted` leaves [`Engine::history`]: undo no longer
    /// pulls a tree that grew out by the roots.
    fn rooted(&mut self, planted: u64) {
        self.history.retain(|&op| op != planted);
        self.edits.forget(planted);
    }

    /// A young tree grows into a larger young shape on the next tick (see
    /// [`Command::Grow`]): `from` at `at` gives way to `to` at `to_at`.
    /// Not undoable, not counted as harvest. Returns the op id.
    pub fn grow(&mut self, planted: u64, at: IVec3, from: Arc<Prefab>, to_at: IVec3, to: Arc<Prefab>) -> u64 {
        self.rooted(planted);
        let op_id = self.next_op();
        self.sim.submit(Command::Grow { op_id, at, from, into: Growth::Shape { at: to_at, prefab: to } });
        op_id
    }

    /// A young tree of species `kind` (as planted) grows into a grown one,
    /// as big as the woods' own, its trunk rising from `base` where the
    /// young one (`from` at `at`) stood; `seed` picks its shape. It is
    /// drawn on another thread, then grows from the roots up a slice of
    /// rows a tick (a second or two for a broad crown).
    pub fn grow_tree(&mut self, planted: u64, at: IVec3, from: Arc<Prefab>, kind: usize, seed: u32, base: IVec3) {
        self.rooted(planted);
        let kind = grown_kind(kind);
        let _ = papinvox_core::flora::grown_ready(kind, seed, res());
        self.field.growing.push(Growing { kind, seed, base, from: Some((at, from)), next: None });
    }

    /// Trees growing up: a few rows each, once drawn.
    pub(in crate::engine) fn grow_trees(&mut self) {
        if self.field.growing.is_empty() {
            return;
        }
        // one tree a tick, a slice of rows of at most about this many cells
        // (a few milliseconds)
        const CELLS: usize = 15_000;
        let mut done = vec![];
        for i in 0..self.field.growing.len() {
            let g = &self.field.growing[i];
            let Some(tree) = papinvox_core::flora::grown_ready(g.kind, g.seed, res()) else { continue };
            let y = g.next.unwrap_or(tree.lo.y);
            let (mut end, mut cells) = (y, 0);
            while end < tree.hi.y && (end == y || cells + tree.rows(end, end + 1).iter().map(|r| r.1 as usize).sum::<usize>() <= CELLS) {
                cells += tree.rows(end, end + 1).iter().map(|r| r.1 as usize).sum::<usize>();
                end += 1;
            }
            let (at, from) = g.from.clone().unwrap_or((g.base, Arc::new(Prefab::new(IVec3::ZERO))));
            let into = Growth::Tree { kind: g.kind, seed: g.seed, base: g.base, rows: [y, end] };
            let op_id = self.next_op();
            self.sim.submit(Command::Grow { op_id, at, from, into });
            let g = &mut self.field.growing[i];
            g.from = None;
            g.next = Some(end);
            if end >= tree.hi.y {
                done.push(i);
            }
            break;
        }
        for i in done.into_iter().rev() {
            self.field.growing.swap_remove(i);
        }
    }

    /// Trees still growing up.
    pub fn trees_growing(&self) -> usize {
        self.field.growing.len()
    }
}

pub(super) fn tree(kind: usize, r: i32, turn: i32) -> Prefab {
    let (_, trunk, leaf) = TREES[kind];
    let dm = r.min(2);
    let mut model = Sapling {
        plan: Prefab::new(IVec3::new(16, 31, 16) * dm),
        dm,
        trunk,
        leaf,
        seed: turn + kind as i32,
        accent: [FLOWER_PINK, LEAVES_WILLOW, LEAVES_LIME, LEAVES_AUTUMN, LEAVES][kind],
    };
    if leaf == LEAVES_PINE {
        model.conifer();
    } else {
        model.branching(kind);
    }
    model.finish(r, turn)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn young_trees_have_individual_crowns_and_fit_the_clipboard() {
        let mut outlines = std::collections::BTreeSet::new();
        for (i, &(_, bark, leaves)) in TREES.iter().enumerate() {
            for r in [1, 2, 4, 8] {
                let p = tree(i, r, i as i32);
                assert!(p.cells.len() <= papinvox_core::prefab::MAX_CELLS);
                assert_eq!(p.get(IVec3::new(8, 5, 8) * r), bark);
                assert!(p.cells.contains(&leaves));
                let cells = p.solid() / (r * r * r) as usize;
                assert!(cells > 480, "{i} {cells}");
                if r == 4 {
                    outlines.insert(cells);
                }
            }
        }
        assert_eq!(outlines.len(), TREES.len());
    }
}
