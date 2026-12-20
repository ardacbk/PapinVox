//! Cooling follows physical contacts, including fleeting impacts before a
//! water cell settles. Burning fragments keep their fuel in pattern space.
use super::*;
use crate::{
    body::VoxelBody,
    water::{Hit, Water},
    world::{BRICKS_PER_AXIS, CHUNK},
};
use std::collections::BTreeSet;

fn might(brick: &Brick, material: MaterialId) -> bool {
    match brick {
        Brick::Empty => false,
        Brick::Uniform(m) => *m == material,
        Brick::Packed(p) => p.may_contain(material),
        Brick::Mixed(v) => v.contains(&material),
    }
}

fn touching(world: &World, c: IVec3) -> bool {
    DIRS.iter().any(|&d| world.material(c + d) == ids::WATER)
}

pub(super) fn wet(world: &World, b: IVec3, mut hot: impl Iterator<Item = IVec3>) -> bool {
    let r = crate::res();
    let c = b * r;
    let neighbour = |p| world.brick(brick_of(p)).is_some_and(|brick| might(brick, ids::WATER));
    let near = neighbour(c)
        || DIRS.iter().any(|&d| {
            let outer = c + d.max(IVec3::ZERO) * r + d.min(IVec3::ZERO);
            brick_of(c) != brick_of(outer) && neighbour(outer)
        });
    near && hot.any(|p| touching(world, p))
}

/// A derived index of burning cells on one body. Only the material revision
/// invalidates it. A rotation never changes a cell's fuel deadline.
#[derive(Debug, Clone)]
pub(super) struct Wicks {
    revision: u64,
    groups: BTreeMap<(i32, i32, i32), Vec<IVec3>>,
}

fn key(p: IVec3) -> (i32, i32, i32) {
    let b = block_of(p);
    (b.x, b.y, b.z)
}

fn burners() -> Vec<MaterialId> {
    material::glows().into_iter().filter(|m| m.flame > 0.).map(|m| m.id).collect()
}

impl Fire {
    /// Only a new wet face or a newly placed burning surface can create a
    /// contact on static land. Visit the adjacent bricks, then check the
    /// exact cells. A neighbouring column in the same brick is insufficient.
    pub(crate) fn cool_land(&mut self, world: &mut World, changes: &[ChangeSet], hits: &[Hit], initial: bool) -> ChangeSet {
        let hot = burners();
        let mut marked = BTreeMap::new();
        for &Hit { body, cell } in hits {
            if body == 0 && hot.contains(&world.material(cell)) {
                marked.insert(key(cell), cell);
            }
        }
        let mut bricks = BTreeSet::new();
        let mut inspect = |b: IVec3, brick: &Brick| {
            if hot.iter().any(|&m| might(brick, m)) {
                bricks.insert(b.to_array());
            }
        };
        if initial {
            for &at in world.chunk_coords() {
                let chunk = world.chunk(at).unwrap();
                if chunk.is_collapsed() && !hot.iter().any(|&m| might(chunk.brick(0), m)) {
                    continue;
                }
                let n = BRICKS_PER_AXIS;
                for (i, brick) in chunk.bricks().enumerate() {
                    let i = i as i32;
                    inspect(at * (CHUNK / BRICK) + IVec3::new(i % n, i / n % n, i / n / n), brick);
                }
            }
        } else {
            for cs in changes {
                if !cs.runs.iter().any(|r| r.new == ids::WATER || hot.contains(&r.new)) {
                    continue;
                }
                for &b in &cs.bricks {
                    for k in std::iter::once(b).chain(DIRS.iter().map(|d| b + *d)) {
                        if let Some(brick) = world.brick(k) {
                            inspect(k, brick);
                        }
                    }
                }
            }
        }
        for k in bricks {
            let b = IVec3::from_array(k);
            let Some(brick) = world.brick(b) else { continue };
            // Skip the whole brick when all seven bricks are dry.
            if !might(brick, ids::WATER) && !DIRS.iter().any(|d| world.brick(b + *d).is_some_and(|n| might(n, ids::WATER))) {
                continue;
            }
            for i in 0..BRICK.pow(3) {
                let m = brick.get(i as usize);
                if !hot.contains(&m) {
                    continue;
                }
                let c = b * BRICK + IVec3::new(i % BRICK, i / BRICK % BRICK, i / (BRICK * BRICK));
                if touching(world, c) {
                    marked.insert(key(c), c);
                }
            }
        }
        let mut writes = vec![];
        for (block, face) in marked {
            self.burning.remove(&block);
            self.steam.push(face.as_vec3() + 0.5);
            for c in cells(IVec3::from(block)) {
                if hot.contains(&world.material(c)) {
                    writes.push((c, ids::CHAR));
                }
            }
        }
        if writes.is_empty() {
            ChangeSet::default()
        } else {
            world.write_cells(&writes)
        }
    }

    /// Anchor the unspent burn time to each fragment before its source
    /// cells disappear. Other luminous materials (lamps) have no fuel clock.
    pub(crate) fn detach(&mut self, b: &VoxelBody) {
        if self.burning.is_empty() {
            return;
        }
        for (p, m) in b.solid_cells() {
            if m != ids::EMBER {
                continue;
            }
            let (x, y, z) = key(b.pattern + p);
            if let Some(&end) = self.burning.get(&(x, y, z)) {
                self.loose.insert((b.id, x, y, z), end);
            }
        }
    }

    /// A saw cut can divide a burning block between two moving pieces.
    /// Keep its original fuel deadline on each surviving fragment and
    /// discard the timer for any section completely removed by the cut.
    pub(crate) fn repartition(&mut self, parent: u64, parts: &[VoxelBody]) {
        self.moving.remove(&parent);
        if self.loose.is_empty() {
            return;
        }
        let first = (parent, i32::MIN, i32::MIN, i32::MIN);
        let last = (parent, i32::MAX, i32::MAX, i32::MAX);
        let fuel: BTreeMap<_, _> = self.loose.range(first..=last).map(|(&(_, x, y, z), &t)| ((x, y, z), t)).collect();
        if fuel.is_empty() {
            return;
        }
        for &(x, y, z) in fuel.keys() {
            self.loose.remove(&(parent, x, y, z));
        }
        for b in parts {
            for (p, m) in b.solid_cells() {
                if m != ids::EMBER {
                    continue;
                }
                let k = key(b.pattern + p);
                if let Some(&end) = fuel.get(&k) {
                    self.loose.insert((b.id, k.0, k.1, k.2), end);
                }
            }
        }
    }

    pub(crate) fn retain_bodies(&mut self, bodies: &[VoxelBody]) {
        let alive = |id: u64| bodies.binary_search_by_key(&id, |b| b.id).is_ok();
        self.moving.retain(|&id, _| alive(id));
        self.loose.retain(|&(id, _, _, _), _| alive(id));
    }

    pub(crate) fn cool_bodies(&mut self, world: &World, water: &Water, bodies: &mut [VoxelBody], hits: &[Hit], tick: u64) {
        self.retain_bodies(bodies);
        if (water.total == 0 && hits.is_empty() && self.loose.is_empty()) || bodies.is_empty() {
            return;
        }
        let mut materials = None;
        for b in bodies {
            let any_hits = hits.iter().any(|h| h.body == b.id);
            let (lo, hi) = b.world_aabb();
            let wet = water.total != 0 && water.region(lo, hi).0;
            let first = (b.id, i32::MIN, i32::MIN, i32::MIN);
            let last = (b.id, i32::MAX, i32::MAX, i32::MAX);
            let due = self.loose.range(first..=last).any(|(_, end)| *end <= tick);
            if !wet && !any_hits && !due {
                continue;
            }
            if self.moving.get(&b.id).is_none_or(|w| w.revision != b.revision) {
                let hot = materials.get_or_insert_with(burners);
                let mut w = Wicks { revision: b.revision, groups: BTreeMap::new() };
                for (c, m) in b.solid_cells() {
                    if hot.contains(&m) {
                        w.groups.entry(key(b.pattern + c)).or_default().push(c);
                    }
                }
                self.moving.insert(b.id, w);
            }
            let index = &self.moving[&b.id];
            let mut charred = vec![];
            for (&(x, y, z), group) in &index.groups {
                let k = (b.id, x, y, z);
                let spent = self.loose.get(&k).is_some_and(|&end| end <= tick);
                let hit = if any_hits { hits.iter().find(|h| h.body == b.id && key(h.cell + b.pattern) == (x, y, z)).map(|h| h.cell) } else { None };
                let soaked = hit.or_else(|| {
                    if wet {
                        group.iter().copied().find(|c| {
                            let p = b.to_world(c.as_vec3() + 0.5).floor().as_ivec3();
                            world.material(p) == ids::WATER || touching(world, p)
                        })
                    } else {
                        None
                    }
                });
                if let Some(c) = soaked {
                    self.steam.push(b.to_world(c.as_vec3() + 0.5));
                }
                if spent || soaked.is_some() {
                    self.loose.remove(&k);
                    charred.extend(group.iter().copied().filter(|&p| soaked.is_some() || b.get(p) == ids::EMBER));
                }
            }
            if !charred.is_empty() {
                b.char_cells(&charred);
            }
        }
    }
}
