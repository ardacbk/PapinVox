//! Fire: 10 cm blocks that burn. A block catches fire when something in it
//! burns ([`crate::material::Material::burn`]); what burns turns to glowing
//! embers ([`ids::EMBER`], which light their surroundings) and, when the
//! block's burn time is up, to nothing, so what it held up falls. Ten times a
//! second each burning block may set fire to its neighbours: upwards most
//! readily, downwards least. Water touching a burning face puts the block out
//! and leaves char. A wall or a diagonal gap insulates the fuel.
//!
//! Like physics and water the fire works on 10 cm blocks whatever the voxel
//! size, and like everything in the simulation it is deterministic: the
//! chances come from a hash of the tick and the block.

use crate::material::{self, ids};
use crate::rng::hash2;
use crate::world::{brick_of, cell_index_in_brick, Brick, ChangeSet, MaterialId, World, AIR, BRICK};
use glam::{IVec3, Vec3};

mod contact;
use std::collections::BTreeMap;

/// The fire updates every this many ticks (10 Hz).
pub const EVERY_TICKS: u64 = 6;
/// At most this many blocks burn at once; more do not catch fire.
pub const MAX_BURNING: usize = 8192;
/// Chances in a thousand, per update, that a burning block sets fire to the
/// block above, beside or below it.
const SPREAD_UP: u32 = 250;
const SPREAD_SIDE: u32 = 60;
const SPREAD_DOWN: u32 = 20;

const DIRS: [IVec3; 6] = [IVec3::Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z, IVec3::NEG_Y];

/// Does the 10 cm block holding cell `at` hold anything that burns?
pub fn can_burn(world: &World, at: IVec3) -> bool {
    let b = block_of(at);
    let brick = block_brick(world, b);
    cells(b).any(|c| material::burn(block_material(world, brick, c)) > 0.0)
}

/// The burning blocks, each with the tick it burns out in.
#[derive(Clone, Debug, Default)]
pub struct Fire {
    burning: BTreeMap<(i32, i32, i32), u64>,
    pub(crate) loose: BTreeMap<(u64, i32, i32, i32), u64>,
    moving: BTreeMap<u64, contact::Wicks>,
    /// Contact points that produced steam in the last tick (cosmetic).
    pub steam: Vec<Vec3>,
}

/// The 10 cm block holding a cell.
pub fn block_of(cell: IVec3) -> IVec3 {
    cell.div_euclid(IVec3::splat(crate::res()))
}

/// The cells of a 10 cm block, in (z, y, x) order.
fn cells(b: IVec3) -> impl Iterator<Item = IVec3> {
    let r = crate::res();
    let o = b * r;
    (0..r).flat_map(move |z| (0..r).flat_map(move |y| (0..r).map(move |x| o + IVec3::new(x, y, z))))
}

// At the supported resolutions a fire block fits inside a single brick.
// Keep a world lookup fallback for blocks spanning brick boundaries.
fn block_brick(world: &World, b: IVec3) -> Option<&Brick> {
    let r = crate::res();
    let start = b * r;
    let brick = brick_of(start);
    if BRICK % r == 0 || brick_of(start + IVec3::splat(r - 1)) == brick {
        Some(world.brick(brick).unwrap_or(&Brick::Empty))
    } else {
        None
    }
}

fn block_material(world: &World, brick: Option<&Brick>, c: IVec3) -> MaterialId {
    brick.map_or_else(|| world.material(c), |v| v.get(cell_index_in_brick(c)))
}

fn contains_water(world: &World, b: IVec3) -> bool {
    let brick = block_brick(world, b);
    match brick {
        Some(Brick::Empty) => false,
        Some(Brick::Uniform(m)) => *m == ids::WATER,
        Some(Brick::Packed(p)) if !p.may_contain(ids::WATER) => false,
        _ => cells(b).any(|c| block_material(world, brick, c) == ids::WATER),
    }
}

impl Fire {
    pub fn is_empty(&self) -> bool {
        self.burning.is_empty() && self.loose.is_empty()
    }

    /// Number of burning blocks on the land and on detached pieces.
    pub fn len(&self) -> usize {
        self.burning.len() + self.loose.len()
    }

    /// Is this 10 cm block burning?
    pub fn is_burning(&self, block: IVec3) -> bool {
        self.burning.contains_key(&(block.x, block.y, block.z))
    }

    /// Burning land blocks and the tick each burns out in, in block order (saves).
    pub fn blocks(&self) -> Vec<(IVec3, u64)> {
        self.burning.iter().map(|(&(x, y, z), &t)| (IVec3::new(x, y, z), t)).collect()
    }

    pub fn from_blocks(blocks: Vec<(IVec3, u64)>) -> Self {
        Self { burning: blocks.into_iter().map(|(b, t)| ((b.x, b.y, b.z), t)).collect(), ..Self::default() }
    }

    pub fn state_hash(&self) -> u64 {
        let mut h = 0u64;
        for (&(x, y, z), &t) in &self.burning {
            h = h.rotate_left(9) ^ (hash2(hash2(x as u32, y, z), t as i32, 0x11) as u64) ^ t;
        }
        for (&(id, x, y, z), &t) in &self.loose {
            h = h.rotate_left(11) ^ id.rotate_left(33) ^ hash2(hash2(x as u32, y, z), t as i32, 0x91) as u64 ^ t;
        }
        h
    }

    /// Set fire to the block holding cell `at` in tick `tick`: its burning
    /// cells turn to embers. An empty change when nothing in it burns, it is
    /// already burning, or too many blocks burn.
    pub fn ignite(&mut self, world: &mut World, at: IVec3, tick: u64) -> ChangeSet {
        self.light(world, at, tick, true)
    }

    pub(crate) fn light(&mut self, world: &mut World, at: IVec3, tick: u64, contact: bool) -> ChangeSet {
        let mut writes = vec![];
        self.catch(world, block_of(at), tick, &mut writes, contact);
        if writes.is_empty() {
            return ChangeSet::default();
        }
        world.write_cells(&writes)
    }

    /// Light block `b` if it holds something that burns: note when it burns
    /// out and add its ember writes.
    fn catch(&mut self, world: &World, b: IVec3, tick: u64, writes: &mut Vec<(IVec3, MaterialId)>, contact: bool) {
        if self.burning.len() >= MAX_BURNING || self.is_burning(b) {
            return;
        }
        let mut longest = 0.0f32;
        let start = writes.len();
        let brick = block_brick(world, b);
        if matches!(brick, Some(Brick::Empty)) {
            return;
        }
        for c in cells(b) {
            let t = material::burn(block_material(world, brick, c));
            if t > 0.0 {
                longest = longest.max(t);
                writes.push((c, ids::EMBER));
            }
        }
        if writes.len() > start {
            if contact && contact::wet(world, b, writes[start..].iter().map(|v| v.0)) {
                writes.truncate(start);
                return;
            }
            let ticks = (longest * crate::sim::TICK_HZ as f32).ceil().max(1.0) as u64;
            self.burning.insert((b.x, b.y, b.z), tick + ticks);
        }
    }

    /// One update: blocks with a wet face go out (embers to
    /// char), blocks whose time is up burn away (embers to air), and the
    /// others may set fire to their neighbours. All writes land in one change.
    pub fn step(&mut self, world: &mut World, tick: u64) -> ChangeSet {
        self.advance(world, tick, true, true)
    }

    pub(crate) fn advance(&mut self, world: &mut World, tick: u64, contact: bool, water: bool) -> ChangeSet {
        let embers = |b: IVec3, to: MaterialId, writes: &mut Vec<(IVec3, MaterialId)>| {
            let brick = block_brick(world, b);
            writes.extend(cells(b).filter(|&c| block_material(world, brick, c) == ids::EMBER).map(|c| (c, to)));
        };
        let mut writes = vec![];
        let mut done = vec![];
        let mut catch = vec![];
        for (&(x, y, z), &end) in &self.burning {
            let b = IVec3::new(x, y, z);
            let wet = if contact {
                let brick = block_brick(world, b);
                let mut hot = cells(b).filter(|&c| block_material(world, brick, c) == ids::EMBER).peekable();
                if hot.peek().is_none() {
                    // The last ember may have been cut out or fallen away.
                    done.push(b);
                    continue;
                }
                water && contact::wet(world, b, hot)
            } else {
                contains_water(world, b) || contains_water(world, b + IVec3::Y)
            };
            if wet {
                if contact {
                    self.steam.push((b.as_vec3() + 0.5) * crate::res() as f32);
                }
                embers(b, ids::CHAR, &mut writes);
                done.push(b);
                continue;
            }
            if end <= tick {
                embers(b, AIR, &mut writes);
                done.push(b);
                continue;
            }
            for (k, d) in DIRS.iter().enumerate() {
                let chance = match d.y {
                    1 => SPREAD_UP,
                    0 => SPREAD_SIDE,
                    _ => SPREAD_DOWN,
                };
                let h = hash2(hash2(tick as u32 ^ 0xF12E, x, y), z, k as i32);
                if h % 1000 < chance {
                    catch.push(b + *d);
                }
            }
        }
        for b in done {
            self.burning.remove(&(b.x, b.y, b.z));
        }
        // the blocks that catch fire burn no earlier than the next update
        catch.sort_unstable_by_key(|b| (b.z, b.y, b.x));
        catch.dedup();
        for b in catch {
            self.catch(world, b, tick, &mut writes, contact && water);
        }
        if writes.is_empty() {
            return ChangeSet::default();
        }
        world.write_cells(&writes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{parse_replay, run_headless, write_replay, Command, Sim};

    /// A log post on stone holding a plank deck, and a log post standing in
    /// a pool.
    fn scene() -> World {
        let mut w = World::with_chunks(IVec3::new(4, 2, 4));
        w.fill_box(IVec3::ZERO, IVec3::new(128, 8, 128), ids::STONE);
        w.fill_box(IVec3::new(40, 8, 40), IVec3::new(42, 30, 42), ids::LOG);
        w.fill_box(IVec3::new(34, 30, 34), IVec3::new(48, 31, 48), ids::PLANKS);
        w
    }

    /// Set at its foot, the post burns up to the deck, glows on the way and
    /// burns away, and the deck falls; stone never burns. The log replays.
    #[test]
    fn a_burning_post_brings_down_its_deck_and_replays() {
        crate::set_res(1);
        let mut sim = Sim::new(scene());
        sim.submit(Command::Ignite { at: IVec3::new(40, 6, 40) });
        sim.step();
        assert!(sim.fire.is_empty(), "stone does not burn");
        sim.submit(Command::Ignite { at: IVec3::new(40, 9, 40) });
        let mut most = 0;
        let mut embers_seen = false;
        for _ in 0..60 * 60 {
            sim.step();
            most = most.max(sim.fire.len());
            embers_seen |= sim.world.material(IVec3::new(41, 20, 41)) == ids::EMBER;
        }
        assert!(embers_seen, "the fire climbed the post");
        assert!(most > 20, "{most} blocks burned at once");
        assert_eq!(sim.world.material(IVec3::new(40, 9, 40)), AIR, "the foot burned away");
        assert!(sim.counters.detached_clusters > 0, "what the post held up came loose");
        let again = run_headless(scene(), &parse_replay(&write_replay(&sim.log)).unwrap(), sim.tick);
        assert_eq!(again.digest(), sim.digest());
    }

    /// Water over a burning block puts it out and leaves char; a save in the
    /// middle of a fire carries on exactly.
    #[test]
    fn water_puts_fire_out_and_a_save_carries_on() {
        crate::set_res(1);
        let mut sim = Sim::new(scene());
        sim.submit(Command::Ignite { at: IVec3::new(41, 15, 41) });
        for _ in 0..30 {
            sim.step();
        }
        assert!(!sim.fire.is_empty());
        // checkpoint mid-fire: the loaded run matches the running one
        let p = crate::gen::GenParams { chunks: IVec3::new(4, 2, 4), scene: crate::gen::Scene::Stored, ..Default::default() };
        let bytes = crate::save::write_checkpoint(&sim, &p);
        let (mut back, _) = crate::save::read_checkpoint(&bytes).unwrap();
        for _ in 0..120 {
            sim.step();
            back.step();
        }
        assert_eq!(back.digest(), sim.digest());
        // water on the deck: the plank under it goes out
        let mut fire = Fire::default();
        let mut w = scene();
        let plank = IVec3::new(36, 30, 36);
        fire.ignite(&mut w, plank, 0);
        assert!(fire.is_burning(plank));
        assert_eq!(w.material(plank), ids::EMBER);
        w.write_cells(&[(plank + IVec3::Y, ids::WATER)]);
        fire.step(&mut w, 6);
        assert!(!fire.is_burning(plank));
        assert_eq!(w.material(plank), ids::CHAR);
    }
}
