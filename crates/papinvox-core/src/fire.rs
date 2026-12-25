//! Fire: bricks (10 cm blocks) that burn. A block catches fire when something in it
//! burns ([`crate::material::Material::burn`]); what burns turns to glowing
//! embers ([`ids::EMBER`], which light their surroundings) and, when the
//! block's burn time is up, to nothing, so what it held up falls. Ten times a
//! second each burning block may set fire to its neighbours: upwards most
//! readily, downwards least. Water touching a burning face puts the block out
//! and leaves char. A wall or a diagonal gap insulates the fuel.
//!
//! Like everything in the simulation it is deterministic: the chances come
//! from a hash of the tick and the block.

use crate::fasthash::FastSet;
use crate::material::{self, ids};
use crate::rng::hash2;
use crate::world::{brick_of, Brick, ChangeSet, MaterialId, World, AIR, BRICK, CELLS_PER_BRICK};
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
    world.brick(brick_of(at)).is_some_and(|b| (0..CELLS_PER_BRICK).any(|i| material::burn(b.get(i)) > 0.0))
}

/// The burning blocks, each with the tick it burns out in.
#[derive(Clone, Debug, Default)]
pub struct Fire {
    burning: BTreeMap<(i32, i32, i32), u64>,
    pub(crate) loose: BTreeMap<(u64, i32, i32, i32), u64>,
    moving: BTreeMap<u64, contact::Wicks>,
    /// The bricks of the land with something in them that burns: water gets
    /// to thousands of bricks a tick, and next to none of them has a flame
    /// near. (Derived; one that burned out stays until water comes by.)
    lit: FastSet<IVec3>,
    /// Contact points that produced steam in the last tick (cosmetic).
    pub steam: Vec<Vec3>,
}

/// The cells of block `b` with their materials, in (z, y, x) order.
fn cells(world: &World, b: IVec3) -> impl Iterator<Item = (IVec3, MaterialId)> + '_ {
    let brick = world.brick(b).unwrap_or(&Brick::Empty);
    let n = if matches!(brick, Brick::Empty) { 0 } else { CELLS_PER_BRICK };
    (0..n).map(move |i| (b * BRICK + cell_in_brick(i), brick.get(i)))
}

fn cell_in_brick(i: usize) -> IVec3 {
    let i = i as i32;
    IVec3::new(i % BRICK, i / BRICK % BRICK, i / (BRICK * BRICK))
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
        let mut writes = vec![];
        self.catch(world, brick_of(at), tick, &mut writes);
        if writes.is_empty() {
            return ChangeSet::default();
        }
        world.write_cells(&writes)
    }

    /// Light block `b` if it holds something dry that burns: note when it
    /// burns out and add its ember writes.
    fn catch(&mut self, world: &World, b: IVec3, tick: u64, writes: &mut Vec<(IVec3, MaterialId)>) {
        if self.burning.len() >= MAX_BURNING || self.is_burning(b) {
            return;
        }
        let mut longest = 0.0f32;
        let start = writes.len();
        for (c, m) in cells(world, b) {
            let t = material::burn(m);
            if t > 0.0 {
                longest = longest.max(t);
                writes.push((c, ids::EMBER));
            }
        }
        if writes.len() > start {
            if contact::wet(world, b, writes[start..].iter().map(|v| v.0)) {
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
        let embers = |b: IVec3| cells(world, b).filter(|c| c.1 == ids::EMBER).map(|c| c.0);
        let mut writes = vec![];
        let mut done = vec![];
        let mut catch = vec![];
        for (&(x, y, z), &end) in &self.burning {
            let b = IVec3::new(x, y, z);
            let mut hot = embers(b).peekable();
            if hot.peek().is_none() {
                // The last ember may have been cut out or fallen away.
                done.push(b);
                continue;
            }
            if contact::wet(world, b, hot) {
                self.steam.push((b.as_vec3() + 0.5) * BRICK as f32);
                writes.extend(embers(b).map(|c| (c, ids::CHAR)));
                done.push(b);
                continue;
            }
            if end <= tick {
                writes.extend(embers(b).map(|c| (c, AIR)));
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
            self.catch(world, b, tick, &mut writes);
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
    use crate::replay::{parse_replay, write_replay};
    use crate::scene::dm;
    use crate::sim::{run_headless, Command, Sim};

    /// A log post on stone holding a plank deck, and a log post standing in
    /// a pool.
    fn scene() -> World {
        let mut w = World::with_chunks(dm(4, 2, 4));
        w.fill_box(IVec3::ZERO, dm(128, 8, 128), ids::STONE);
        w.fill_box(dm(40, 8, 40), dm(42, 30, 42), ids::LOG);
        w.fill_box(dm(34, 30, 34), dm(48, 31, 48), ids::PLANKS);
        w
    }

    /// Set at its foot, the post burns up to the deck, glows on the way and
    /// burns away, and the deck falls; stone never burns. The log replays.
    #[test]
    fn a_burning_post_brings_down_its_deck_and_replays() {
        let mut sim = Sim::new(scene());
        sim.submit(Command::Ignite { at: dm(40, 6, 40) });
        sim.step();
        assert!(sim.fire.is_empty(), "stone does not burn");
        sim.submit(Command::Ignite { at: dm(40, 9, 40) });
        let mut most = 0;
        let mut embers_seen = false;
        for _ in 0..60 * 60 {
            sim.step();
            most = most.max(sim.fire.len());
            embers_seen |= sim.world.material(dm(41, 20, 41)) == ids::EMBER;
        }
        assert!(embers_seen, "the fire climbed the post");
        assert!(most > 20, "{most} blocks burned at once");
        assert_eq!(sim.world.material(dm(40, 9, 40)), AIR, "the foot burned away");
        assert!(sim.counters.detached_clusters > 0, "what the post held up came loose");
        let again = run_headless(scene(), &parse_replay(&write_replay(&sim.log)).unwrap(), sim.tick);
        assert_eq!(again.digest(), sim.digest());
    }

    /// Water over a burning block puts it out and leaves char; a save in the
    /// middle of a fire carries on exactly.
    #[test]
    fn water_puts_fire_out_and_a_save_carries_on() {
        let mut sim = Sim::new(scene());
        sim.submit(Command::Ignite { at: dm(41, 15, 41) });
        for _ in 0..30 {
            sim.step();
        }
        assert!(!sim.fire.is_empty());
        // checkpoint mid-fire: the loaded run matches the running one
        let p = crate::gen::GenParams { chunks: dm(4, 2, 4), scene: crate::gen::Scene::Stored, ..Default::default() };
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
        let plank = dm(36, 30, 36);
        fire.ignite(&mut w, plank, 0);
        assert!(fire.is_burning(brick_of(plank)));
        assert_eq!(w.material(plank), ids::EMBER);
        w.fill_box(dm(36, 31, 36), dm(37, 32, 37), ids::WATER);
        fire.step(&mut w, 6);
        assert!(!fire.is_burning(brick_of(plank)));
        assert_eq!(w.material(plank), ids::CHAR);
    }

    /// What is noted down as alight holds every brick that is, whoever set
    /// it alight: a spreading fire, a player, a save.
    #[test]
    fn every_burning_brick_is_noted() {
        let all_noted = |sim: &Sim| {
            let hot = crate::material::glows().into_iter().filter(|m| m.flame > 0.0).map(|m| m.id).collect::<Vec<_>>();
            let bricks = sim.world.chunk_coords().flat_map(|c| (0..64).map(move |i| c * 4 + IVec3::new(i % 4, i / 4 % 4, i / 16)));
            let alight: Vec<IVec3> = bricks.filter(|&b| cells(&sim.world, b).any(|(_, m)| hot.contains(&m))).collect();
            let missed: Vec<_> = alight.iter().filter(|b| !sim.fire.lit.contains(*b)).collect();
            assert!(missed.is_empty(), "tick {}: {missed:?} of {}", sim.tick, alight.len());
            alight.len()
        };
        let mut sim = Sim::new(scene());
        sim.submit(Command::Ignite { at: dm(41, 28, 41) });
        let coals = crate::world::EditShape::Box { min: dm(60, 8, 60), max: dm(63, 9, 63) };
        sim.submit(Command::Edit { op_id: 1, shape: coals, material: ids::EMBER });
        let mut most = 0;
        for _ in 0..40 {
            for _ in 0..15 {
                sim.step();
            }
            most = most.max(all_noted(&sim));
        }
        assert!(most > 20, "{most} bricks burned");
        let p = crate::gen::GenParams { chunks: dm(4, 2, 4), scene: crate::gen::Scene::Stored, ..Default::default() };
        all_noted(&crate::save::read_checkpoint(&crate::save::write_checkpoint(&sim, &p)).unwrap().0);
    }
}
