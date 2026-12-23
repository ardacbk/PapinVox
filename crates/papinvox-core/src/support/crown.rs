//! Exact six-neighbour leaf distances, advancing 4³-cell frontiers
//! with bit operations. Blocks are allocated only where the search reaches.

#[cfg(test)]
use super::HashSet;
use super::{carries, crown_reach, is_foliage, CellSet, Claimed};
use crate::fasthash::FastMap;
use crate::world::{Brick, MaterialId, World};
use glam::IVec3;
use std::collections::VecDeque;

type Part = Vec<(IVec3, MaterialId)>;
type Queue = VecDeque<(usize, u32)>;

const X0: u64 = 0x1111_1111_1111_1111;
const Y0: u64 = 0x000F_000F_000F_000F;
const Z0: u64 = 0xFFFF;
const X3: u64 = X0 << 3;
const Y3: u64 = Y0 << 12;
const Z3: u64 = Z0 << 48;

fn key(c: IVec3) -> IVec3 {
    c >> 2
}

fn bit(c: IVec3) -> u64 {
    1 << ((c.x & 3) + 4 * (c.y & 3) + 16 * (c.z & 3))
}

fn offset(i: usize) -> IVec3 {
    IVec3::new((i & 3) as i32, ((i >> 2) & 3) as i32, (i >> 4) as i32)
}

/// Six face neighbours in the same word, then spill into the six adjacent words.
fn grow(m: u64) -> u64 {
    (m & !X3) << 1 | (m & !X0) >> 1 | (m & !Y3) << 4 | (m & !Y0) >> 4 | (m & !Z3) << 16 | (m & !Z0) >> 16
}

fn faces(m: u64) -> [u64; 6] {
    [(m & X0) << 3, (m & X3) >> 3, (m & Y0) << 12, (m & Y3) >> 12, (m & Z0) << 48, (m & Z3) >> 48]
}

fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

#[derive(Default)]
pub(super) struct CrownMask(FastMap<IVec3, u64>);

impl CrownMask {
    pub(super) fn contains(&self, c: IVec3) -> bool {
        self.0.get(&key(c)).is_some_and(|m| m & bit(c) != 0)
    }
}

struct Block {
    start: IVec3,
    leaf: u64,
    foreign: u64,
    reached: u64,
    lost: u64,
    fringe: u64,
    contact: u64,
    // Two consecutive BFS levels can be queued for the same block.
    pending: [u64; 2],
    distance: Box<[u32; 64]>,
    neighbours: Option<[usize; 6]>,
}

pub(super) struct Crown {
    cells: Part,
    frame: CellSet,
    seeds: Vec<IVec3>,
    index: FastMap<IVec3, usize>,
    blocks: Vec<Block>,
    queue: Queue,
    contacts: Vec<usize>,
    collecting: usize,
    competing: bool,
    seeding_contacts: bool,
    mask: CrownMask,
    frontier: Vec<IVec3>,
    pub(super) lo: IVec3,
    pub(super) hi: IVec3,
}

impl Crown {
    pub(super) fn new(cells: Part, frame: CellSet, seeds: Vec<IVec3>, lo: IVec3, hi: IVec3) -> Self {
        Self {
            cells,
            frame,
            seeds,
            index: Default::default(),
            blocks: vec![],
            queue: Queue::new(),
            contacts: vec![],
            collecting: 0,
            competing: false,
            seeding_contacts: false,
            mask: CrownMask::default(),
            frontier: vec![],
            lo,
            hi,
        }
    }

    fn block(&mut self, world: &World, claimed: &Claimed, k: IVec3) -> usize {
        if let Some(&i) = self.index.get(&k) {
            return i;
        }
        let start = k * 4;
        self.lo = self.lo.min(start);
        self.hi = self.hi.max(start + IVec3::splat(3));
        let mut leaf = 0;
        let mut foreign = 0;
        match world.brick(start >> 3) {
            None => foreign = u64::MAX,
            Some(Brick::Empty) => {}
            Some(Brick::Uniform(m)) if is_foliage(*m) && claimed.cells.is_empty() && claimed.crowns.is_empty() => leaf = u64::MAX,
            Some(brick) => {
                for i in 0..64 {
                    let c = start + offset(i);
                    let mat = brick.get(crate::world::cell_index_in_brick(c));
                    if is_foliage(mat) && !claimed.contains(&c) {
                        leaf |= 1 << i;
                    } else if carries(mat) && !self.frame.contains(&c) && !claimed.contains(&c) {
                        foreign |= 1 << i;
                    }
                }
            }
        }
        let i = self.blocks.len();
        self.index.insert(k, i);
        self.blocks.push(Block {
            start,
            leaf,
            foreign,
            reached: 0,
            lost: 0,
            fringe: 0,
            contact: 0,
            pending: [0; 2],
            distance: Box::new([0; 64]),
            neighbours: None,
        });
        i
    }

    fn enqueue(&mut self, i: usize, depth: u32, mask: u64) {
        let slot = &mut self.blocks[i].pending[(depth & 1) as usize];
        if *slot == 0 {
            self.queue.push_back((i, depth));
        }
        *slot |= mask;
    }

    fn spread(&mut self, i: usize, depth: u32, mask: u64) {
        let block = &mut self.blocks[i];
        let mut new = if self.competing { mask & block.reached & !block.lost } else { mask & block.leaf & !block.reached };
        if new == 0 {
            return;
        }
        if self.competing {
            for bit in bits(new) {
                // The falling frame wins ties. Once the competing path loses,
                // extending it cannot improve on the frame's shortest path.
                if depth >= block.distance[bit] {
                    new &= !(1 << bit);
                }
            }
            if new == 0 {
                return;
            }
            block.lost |= new;
        } else {
            if depth > crown_reach() {
                block.fringe |= new;
                return;
            }
            block.reached |= new;
            for bit in bits(new) {
                block.distance[bit] = depth;
            }
        }
        self.enqueue(i, depth, new);
    }

    fn pop(&mut self, world: &World, claimed: &Claimed, i: usize, depth: u32) {
        let adj = match self.blocks[i].neighbours {
            Some(a) => a,
            None => {
                let k = key(self.blocks[i].start);
                let a = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Y, IVec3::Y, IVec3::NEG_Z, IVec3::Z].map(|d| self.block(world, claimed, k + d));
                let f = self.blocks[i].foreign;
                let [l, r, d, u, b, t] = a.map(|j| self.blocks[j].foreign);
                self.blocks[i].contact = grow(f) | (l & X3) >> 3 | (r & X0) << 3 | (d & Y3) >> 12 | (u & Y0) << 12 | (b & Z3) >> 48 | (t & Z0) << 48;
                if self.blocks[i].contact != 0 {
                    self.contacts.push(i);
                }
                self.blocks[i].neighbours = Some(a);
                a
            }
        };
        let m = std::mem::take(&mut self.blocks[i].pending[(depth & 1) as usize]);
        self.spread(i, depth + 1, grow(m));
        for (j, mask) in adj.into_iter().zip(faces(m)) {
            self.spread(j, depth + 1, mask);
        }
    }

    /// A bounded batch of seeds, frontier blocks or output blocks. The order
    /// comes from the work lists throughout, including after a checkpoint.
    pub(super) fn step(&mut self, world: &World, claimed: &Claimed) -> bool {
        if !self.seeds.is_empty() {
            for _ in 0..16 {
                let Some(c) = self.seeds.pop() else { break };
                let i = self.block(world, claimed, key(c));
                self.spread(i, 0, bit(c));
            }
        } else if self.seeding_contacts {
            for _ in 0..16 {
                let Some(i) = self.contacts.pop() else {
                    self.seeding_contacts = false;
                    break;
                };
                self.spread(i, 0, self.blocks[i].contact);
            }
        } else if !self.queue.is_empty() {
            for _ in 0..4 {
                let Some((i, depth)) = self.queue.pop_front() else { break };
                self.pop(world, claimed, i, depth);
            }
        } else if !self.competing {
            self.competing = true;
            // All foreign sources must enter at distance zero before the
            // second wave starts.
            self.seeding_contacts = true;
        } else {
            for _ in 0..4 {
                let Some(block) = self.blocks.get(self.collecting) else { return true };
                self.collecting += 1;
                let owned = block.reached & !block.lost;
                if owned != 0 {
                    self.mask.0.insert(key(block.start), owned);
                    let brick = world.brick(block.start >> 3).expect("loaded foliage");
                    self.cells.extend(bits(owned).map(|i| {
                        let p = block.start + offset(i);
                        (p, brick.get(crate::world::cell_index_in_brick(p)))
                    }));
                }
                self.frontier.extend(bits(block.fringe).map(|i| block.start + offset(i)));
            }
        }
        false
    }

    pub(super) fn finish(self) -> (Part, CellSet, CrownMask, Vec<IVec3>) {
        (self.cells, self.frame, self.mask, self.frontier)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{LEAVES, LOG};
    use crate::support::NEIGH;
    use crate::world::Voxel;

    #[test]
    fn crown_masks_match_cell_distances_at_faces_and_reach_limit() {
        let mut world = World::with_chunks(IVec3::new(7, 1, 1));
        world.fill_box(IVec3::new(0, 4, 3), IVec3::new(200, 20, 26), LEAVES);
        let start = IVec3::new(12, 4, 10);
        let trunk = start - IVec3::Y;
        let other = IVec3::new(13, 20, 11);
        for p in [trunk, other] {
            world.fill_box(p, p + IVec3::ONE, LOG);
        }
        let mut claimed = Claimed::default();
        for y in 4..15 {
            claimed.cells.insert(IVec3::new(15, y, 10));
        }
        let leaf = |p: IVec3| world.material(p) == LEAVES && !claimed.contains(&p);
        let flood = |seeds: Vec<IVec3>, allowed: &dyn Fn(IVec3) -> bool, limit: u32| {
            let mut dist = FastMap::default();
            let mut q = VecDeque::from(seeds);
            for &p in &q {
                dist.insert(p, 0);
            }
            while let Some(p) = q.pop_front() {
                let d = dist[&p] + 1;
                if d > limit {
                    continue;
                }
                for n in NEIGH.map(|v| p + v) {
                    if allowed(n) && !dist.contains_key(&n) {
                        dist.insert(n, d);
                        q.push_back(n);
                    }
                }
            }
            dist
        };
        let reached = flood(vec![start], &leaf, crown_reach());
        let contacts = reached.keys().copied().filter(|&p| NEIGH.iter().any(|d| world.get(p + *d) == Voxel::Unloaded || p + *d == other)).collect();
        let competing = flood(contacts, &|p| reached.contains_key(&p), u32::MAX);
        let owned: HashSet<_> = reached.iter().filter(|(p, d)| competing.get(p).is_none_or(|v| *d <= v)).map(|(&p, _)| p).collect();
        let fringe: HashSet<_> = reached.keys().flat_map(|p| NEIGH.map(|d| *p + d)).filter(|&p| leaf(p) && !reached.contains_key(&p)).collect();
        let mut frame = CellSet::default();
        frame.insert(trunk);
        let mut crown = Crown::new(vec![], frame, vec![start], start, start);
        while !crown.step(&world, &claimed) {}
        let (cells, _, mask, frontier) = crown.finish();
        assert_eq!(cells.len(), owned.len());
        assert_eq!(cells.into_iter().map(|(p, _)| p).collect::<HashSet<_>>(), owned);
        assert!(reached.keys().all(|&p| mask.contains(p) == owned.contains(&p)));
        assert!(!fringe.is_empty());
        assert_eq!(frontier.into_iter().collect::<HashSet<_>>(), fringe);
    }
}
