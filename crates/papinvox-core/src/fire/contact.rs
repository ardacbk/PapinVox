//! Cooling follows physical contacts, including fleeting impacts before a
//! water cell settles. Burning fragments keep their fuel in pattern space.
use super::*;
use crate::world::{Brick, MaterialId};
use crate::{body::VoxelBody, crew::survey, material::is_water, water::Hit};

fn might(brick: &Brick, test: impl Fn(MaterialId) -> bool) -> bool {
    match brick {
        Brick::Empty => false,
        Brick::Uniform(m) => test(*m),
        Brick::Packed(p) => p.may_hold(test),
        Brick::Mixed(v) => v.iter().any(|&m| m != AIR && test(m)),
    }
}

fn touching(world: &World, c: IVec3) -> bool {
    DIRS.iter().any(|&d| is_water(world.material(c + d)))
}

/// Does water touch one of the `hot` cells of block `b`?
pub(super) fn wet(world: &World, b: IVec3, hot: &Bits) -> bool {
    near_water(world, b) && wet_face(world, b, hot).is_some()
}

/// The first of these cells of block `b` that water touches.
fn wet_face(world: &World, b: IVec3, hot: &Bits) -> Option<IVec3> {
    bits::cells(*hot).map(|c| b * BRICK + c).find(|&p| touching(world, p))
}

/// Can water touch anything in brick `b`: is there some in it or next to it?
fn near_water(world: &World, b: IVec3) -> bool {
    std::iter::once(IVec3::ZERO).chain(DIRS).any(|d| world.brick(b + d).is_some_and(|n| might(n, is_water)))
}

/// A derived index of burning cells on one body that is wet. Only the material revision
/// invalidates it. A rotation never changes a cell's fuel deadline.
#[derive(Debug, Clone)]
pub(super) struct Wicks {
    revision: u64,
    groups: BTreeMap<(i32, i32, i32), Vec<IVec3>>,
}

fn key(p: IVec3) -> (i32, i32, i32) {
    let b = brick_of(p);
    (b.x, b.y, b.z)
}

/// The blocks, in pattern space, that a body has embers of. (Some of them
/// more than once.)
fn glowing(b: &VoxelBody) -> impl Iterator<Item = (i32, i32, i32)> + '_ {
    let embers = |brick: &[MaterialId; CELLS_PER_BRICK]| bits::of(brick, &|m| m == ids::EMBER);
    let cells = b.cells.bricks().flat_map(move |(q, brick)| bits::cells(embers(brick)).map(move |c| q * BRICK + c));
    let mut last = None;
    cells.map(|p| key(b.pattern + p)).filter(move |&k| last.replace(k) != Some(k))
}

fn burners() -> Vec<MaterialId> {
    material::glows().into_iter().filter(|m| m.flame > 0.).map(|m| m.id).collect()
}

impl Fire {
    /// Chunks of land have come into the world: note what burns there.
    pub(crate) fn meet(&mut self, world: &World, chunks: &[IVec3]) {
        let hot = burners();
        let burns = |m: MaterialId| hot.contains(&m);
        let found = survey(
            || (),
            chunks,
            |_, &at| {
                let chunk = world.chunk(at).filter(|c| c.kinds().any(|b| might(b, burns)));
                let slots = chunk.into_iter().flat_map(|c| c.bricks().enumerate()).filter(|(_, b)| might(b, burns));
                let n = BRICKS_PER_AXIS;
                slots.map(|(i, _)| at * n + IVec3::new(i as i32 % n, i as i32 / n % n, i as i32 / (n * n))).collect::<Vec<_>>()
            },
        );
        self.lit.extend(found.into_iter().flatten());
    }

    /// Cells of the land were written: note what burns there now.
    pub(crate) fn note(&mut self, changes: &[ChangeSet]) {
        let hot = burners();
        for cs in changes.iter().filter(|cs| cs.turned().any(|(_, new)| hot.contains(&new))) {
            self.lit.extend(cs.by_brick().iter().filter(|s| hot.contains(&s.new)).map(|s| s.brick));
        }
    }

    /// Only a new wet face or a newly placed burning surface can create a
    /// contact on static land. Visit the adjacent bricks, then check the
    /// exact cells. A neighbouring column in the same brick is insufficient.
    /// The `initial` land is looked at everywhere it burns.
    pub(crate) fn cool_land(&mut self, world: &mut World, changes: &[ChangeSet], hits: &[Hit], initial: bool) -> ChangeSet {
        if self.lit.is_empty() {
            return ChangeSet::default();
        }
        let hot = burners();
        let burning = |world: &World, b: IVec3| world.brick(b).map_or([0; BRICK as usize], |brick| brick.bits_where(&|m| hot.contains(&m)));
        let mut marked = BTreeMap::new();
        for &Hit { body, cell } in hits {
            if body == 0 && hot.contains(&world.material(cell)) {
                marked.insert(key(cell), cell);
            }
        }
        // (what the water shows has no runs)
        let wets = |cs: &&ChangeSet| !cs.tells_cells() || cs.turned().any(|(_, new)| is_water(new) || hot.contains(&new));
        let mut near: Vec<IVec3> = if initial {
            self.lit.iter().copied().collect()
        } else {
            let round = changes.iter().filter(wets).flat_map(|cs| &cs.bricks).flat_map(|&b| std::iter::once(b).chain(DIRS.map(|d| b + d)));
            round.filter(|b| self.lit.contains(b)).collect()
        };
        near.sort_unstable_by_key(|b| b.to_array());
        near.dedup();
        near.retain(|b| {
            let burns = world.brick(*b).is_some_and(|brick| might(brick, |m| hot.contains(&m)));
            if !burns {
                self.lit.remove(b);
            }
            burns
        });
        for b in near {
            if !near_water(world, b) {
                continue;
            }
            if let Some(c) = wet_face(world, b, &burning(world, b)) {
                marked.insert((b.x, b.y, b.z), c);
            }
        }
        let mut writes = vec![];
        for (block, face) in marked {
            self.burning.remove(&block);
            self.steam.push(face.as_vec3() + 0.5);
            let brick = IVec3::from(block);
            writes.push(Patch { brick, cells: burning(world, brick), material: ids::CHAR });
        }
        paint(world, writes)
    }

    /// Anchor the unspent burn time to each fragment before its source
    /// cells disappear. Other luminous materials (lamps) have no fuel clock.
    pub(crate) fn detach(&mut self, b: &VoxelBody) {
        if self.burning.is_empty() || !b.has_material(|m| m == ids::EMBER) {
            return;
        }
        for k @ (x, y, z) in glowing(b) {
            if let Some(&end) = self.burning.get(&k) {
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
        for b in parts.iter().filter(|b| b.has_material(|m| m == ids::EMBER)) {
            for k in glowing(b) {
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

    pub(crate) fn cool_bodies(&mut self, world: &World, wet: impl Fn(u64) -> bool, bodies: &mut [VoxelBody], hits: &[Hit], tick: u64) {
        self.retain_bodies(bodies);
        if bodies.is_empty() {
            return;
        }
        let mut materials = None;
        for b in bodies {
            let mut charred = vec![];
            // (water can get to any of it, so all that burns is gone over)
            if wet(b.id) || hits.iter().any(|h| h.body == b.id) {
                if self.moving.get(&b.id).is_none_or(|w| w.revision != b.revision) {
                    let hot = materials.get_or_insert_with(burners);
                    let mut w = Wicks { revision: b.revision, groups: BTreeMap::new() };
                    if b.has_material(|m| hot.contains(&m)) {
                        for (c, _) in b.solid_cells().filter(|(_, m)| hot.contains(m)) {
                            w.groups.entry(key(b.pattern + c)).or_default().push(c);
                        }
                    }
                    self.moving.insert(b.id, w);
                }
                let wet = wet(b.id);
                for (&(x, y, z), group) in &self.moving[&b.id].groups {
                    let hit = hits.iter().find(|h| h.body == b.id && key(h.cell + b.pattern) == (x, y, z)).map(|h| h.cell);
                    let soaked = hit.or_else(|| {
                        let reached = |c: &IVec3| {
                            let p = b.to_world(c.as_vec3() + 0.5).floor().as_ivec3();
                            is_water(world.material(p)) || touching(world, p)
                        };
                        group.iter().copied().find(|c| wet && reached(c))
                    });
                    if let Some(c) = soaked {
                        self.steam.push(b.to_world(c.as_vec3() + 0.5));
                        self.loose.remove(&(b.id, x, y, z));
                        charred.extend(group);
                    }
                }
            }
            // what has burned up: of a roof on fire some of it in every tick
            let own = (b.id, i32::MIN, i32::MIN, i32::MIN)..=(b.id, i32::MAX, i32::MAX, i32::MAX);
            let spent: Vec<_> = self.loose.range(own).filter(|(_, end)| **end <= tick).map(|(&k, _)| k).collect();
            for k @ (_, x, y, z) in spent {
                self.loose.remove(&k);
                let foot = IVec3::new(x, y, z) * BRICK - b.pattern;
                charred.extend(bits::cells([u64::MAX; BRICK as usize]).map(|c| foot + c).filter(|&p| b.get(p) == ids::EMBER));
            }
            if !charred.is_empty() {
                b.char_cells(&charred);
            }
        }
    }
}
