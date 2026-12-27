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

use crate::bits::{self, Bits};
use crate::fasthash::{FastMap, FastSet};
use crate::material::{self, ids};
use crate::rng::hash2;
use crate::world::{brick_of, ChangeSet, Patch, World, AIR, BRICK, BRICKS_PER_AXIS, CELLS_PER_BRICK};
use glam::{IVec3, Vec3};

mod contact;
use std::collections::BTreeMap;

/// Each block has its turn every this many ticks (10 Hz).
pub const EVERY_TICKS: u64 = 6;
/// At most this many blocks burn at once; more do not catch fire.
pub const MAX_BURNING: usize = 8192;
/// Chances in a thousand, per update, that a burning block sets fire to the
/// block above, beside or below it.
const SPREAD_UP: u32 = 250;
const SPREAD_SIDE: u32 = 60;
const SPREAD_DOWN: u32 = 20;

/// The wind makes the block downwind catch fire so much more readily, for
/// each m/s, and the one upwind so much less.
const WIND_FANS: f32 = 0.35;
/// From this wind on (m/s) burning bits fly ahead of the fire: chances in a
/// hundred thousand, per update and block and m/s over it.
const BRANDS_FLY: f32 = 7.0;
const BRANDS: f32 = 45.0;

/// The weather a fire burns in.
#[derive(Clone, Copy, Default)]
pub struct Weather<'a> {
    /// The wind at a place (global cells), m/s; None for none.
    pub wind: Option<&'a dyn Fn(Vec3) -> Vec3>,
    /// Millimetres of rain an hour.
    pub rain: f32,
}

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
    /// The burning bits that flew in the last tick, from where to where
    /// (cosmetic).
    pub brands: Vec<(Vec3, Vec3)>,
}

/// Does rain get to block `b`?
fn under_sky(world: &World, b: IVec3) -> bool {
    (1..=150).all(|k| world.brick(b + IVec3::Y * k).is_none_or(|over| over.solid_count() < 64))
}

/// The glowing cells of block `b`.
fn embers(world: &World, b: IVec3) -> Bits {
    world.brick(b).map_or([0; BRICK as usize], |brick| brick.bits_where(&|m| m == ids::EMBER))
}

/// What there is in block `b` that burns and how long it does, seconds.
/// None if there is nothing, or water gets to it.
fn fuel(world: &World, b: IVec3) -> Option<(Bits, f32)> {
    let cells = world.brick(b)?.bits_where(&|m| material::burn(m) > 0.0);
    if !bits::any(&cells) || contact::wet(world, b, &cells) {
        return None;
    }
    Some((cells, world.kinds_of(b, &cells).map(material::burn).fold(0.0, f32::max)))
}

/// In which of the ticks of an update block `b` has its turn. All of a chunk
/// have it together, and not all chunks at once: a village on fire took a
/// tick 40 ms and the next five nothing.
fn turn_of(b: IVec3) -> u64 {
    let c = b.div_euclid(IVec3::splat(BRICKS_PER_AXIS));
    u64::from(hash2(c.x as u32 ^ 0xF1E, c.y, c.z)) % EVERY_TICKS
}

/// What an update brings a burning block.
enum Fate {
    /// The last ember has been cut out or has fallen away.
    Gone,
    /// It is put out, or has burned up: with these embers.
    Out(Bits),
    Spent(Bits),
    /// It burns on and licks at the blocks on these sides ([`DIRS`], a bit
    /// each). A burning bit of it may fly off, with this wind and luck.
    Burns(u8, Option<(Vec3, u32)>),
}

fn fate(world: &World, (b, end): (IVec3, u64), tick: u64, wind: Vec3, rain: f32) -> Fate {
    let hot = embers(world, b);
    if !bits::any(&hot) {
        return Fate::Gone;
    }
    if contact::wet(world, b, &hot) {
        return Fate::Out(hot);
    }
    if end <= tick {
        return Fate::Spent(hot);
    }
    let roll = |salt: i32| hash2(hash2(tick as u32 ^ 0xB0A7, b.x, b.y), b.z, salt);
    // a cloudburst (50 mm/h) puts a block out in five seconds
    if rain > 0.0 && (roll(1) % 10_000) as f32 <= rain * 4.0 && under_sky(world, b) {
        return Fate::Out(hot);
    }
    let speed = wind.length();
    let flies = speed > BRANDS_FLY && ((roll(2) % 100_000) as f32) < BRANDS * (speed - BRANDS_FLY);
    let mut to = 0;
    for (k, d) in DIRS.iter().enumerate() {
        let fan = 1.0 + WIND_FANS * wind.dot(d.as_vec3()).abs();
        let chance = match d.y {
            1 => SPREAD_UP,
            0 if wind.dot(d.as_vec3()) > 0.0 => ((SPREAD_SIDE as f32 * fan) as u32).min(700),
            0 => (SPREAD_SIDE as f32 / fan) as u32,
            _ => SPREAD_DOWN,
        };
        let h = hash2(hash2(tick as u32 ^ 0xF12E, b.x, b.y), b.z, k as i32);
        to |= u8::from(h % 1000 < chance) << k;
    }
    Fate::Burns(to, flies.then(|| (wind, roll(3))))
}

/// Write patches of whole blocks, in any order.
fn paint(world: &mut World, mut patches: Vec<Patch>) -> ChangeSet {
    if patches.is_empty() {
        return ChangeSet::default();
    }
    patches.sort_by_key(|p| (p.brick.z, p.brick.y, p.brick.x));
    world.write_over(patches)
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
        self.catch(world, vec![brick_of(at)], tick, &mut writes);
        paint(world, writes)
    }

    /// Light those of `blocks` that hold something dry that burns: note when
    /// they burn out, and what of them glows from now on.
    fn catch(&mut self, world: &World, mut blocks: Vec<IVec3>, tick: u64, writes: &mut Vec<Patch>) {
        blocks.retain(|&b| !self.is_burning(b));
        let found = crate::crew::each(&blocks, |&b| fuel(world, b));
        for (b, (cells, long)) in blocks.into_iter().zip(found).filter_map(|(b, f)| Some((b, f?))) {
            if self.burning.len() >= MAX_BURNING {
                return;
            }
            let ticks = (long * crate::sim::TICK_HZ as f32).ceil().max(1.0) as u64;
            self.burning.insert((b.x, b.y, b.z), tick + ticks);
            writes.push(Patch { brick: b, cells, material: ids::EMBER });
        }
    }

    /// One update of every block: those with a wet face go out (embers to
    /// char), those whose time is up burn away (embers to air), and the
    /// others may set fire to their neighbours, most readily to those
    /// downwind. A strong wind carries burning bits further, and rain puts
    /// out what lies open to it. All writes land in one change.
    pub fn step(&mut self, world: &mut World, tick: u64, weather: &Weather) -> ChangeSet {
        self.burn(world, self.blocks(), tick, weather)
    }

    /// The same for those whose turn it is in this tick ([`EVERY_TICKS`]).
    pub(crate) fn turn(&mut self, world: &mut World, tick: u64, weather: &Weather) -> ChangeSet {
        let mut due = self.blocks();
        due.retain(|&(b, _)| turn_of(b) == tick % EVERY_TICKS);
        self.burn(world, due, tick, weather)
    }

    fn burn(&mut self, world: &mut World, due: Vec<(IVec3, u64)>, tick: u64, weather: &Weather) -> ChangeSet {
        // (blocks near one another are in the same wind)
        let near = |b: IVec3| b.div_euclid(IVec3::splat(16));
        let mut winds: FastMap<IVec3, Vec3> = FastMap::default();
        if let Some(wind) = weather.wind {
            for k in due.iter().map(|&(b, _)| near(b)) {
                winds.entry(k).or_insert_with(|| wind((k * 16 + 8).as_vec3() * BRICK as f32));
            }
        }
        let (land, rain) = (&*world, weather.rain);
        let fates = crate::crew::each(&due, |&block| fate(land, block, tick, winds.get(&near(block.0)).copied().unwrap_or_default(), rain));
        let middle = |b: IVec3| (b.as_vec3() + 0.5) * BRICK as f32;
        let (mut writes, mut catch) = (vec![], vec![]);
        for ((b, _), fate) in due.into_iter().zip(fates) {
            let (cells, material) = match fate {
                Fate::Burns(to, brand) => {
                    catch.extend((0..).zip(DIRS).filter(|(k, _)| to >> k & 1 != 0).map(|(_, d)| b + d));
                    let Some((wind, h)) = brand else { continue };
                    // it goes up with the smoke and comes down somewhere downwind
                    let far = wind * (0.25 + 1.0 * crate::rng::unit(h)) / crate::BRICK_M;
                    let over = b + IVec3::new(far.x as i32, 8, far.z as i32);
                    let lands = (0..80).map(|k| over - IVec3::Y * k).find(|&p| world.brick(p).is_some_and(|k| k.solid_count() > 0));
                    if let Some(p) = lands.filter(|&p| under_sky(world, p)) {
                        self.brands.push((middle(b), middle(p)));
                        catch.push(p);
                    }
                    continue;
                }
                Fate::Gone => ([0; BRICK as usize], AIR),
                Fate::Spent(cells) => (cells, AIR),
                Fate::Out(cells) => {
                    self.steam.push(middle(b));
                    (cells, ids::CHAR)
                }
            };
            self.burning.remove(&(b.x, b.y, b.z));
            if bits::any(&cells) {
                writes.push(Patch { brick: b, cells, material });
            }
        }
        // the blocks that catch fire burn no earlier than their next turn
        catch.sort_unstable_by_key(|b| (b.z, b.y, b.x));
        catch.dedup();
        self.catch(world, catch, tick, &mut writes);
        paint(world, writes)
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
        fire.step(&mut w, 6, &Weather::default());
        assert!(!fire.is_burning(brick_of(plank)));
        assert_eq!(w.material(plank), ids::CHAR);
    }

    /// A fire takes every tick its part of the time: each block has its turn
    /// once in an update, and no tick has a third of them.
    #[test]
    fn a_large_fire_is_spread_over_the_ticks() {
        let mut w = World::with_chunks(IVec3::new(16, 1, 16));
        let side = 16 * BRICKS_PER_AXIS;
        w.fill_box(IVec3::ZERO, IVec3::new(side, 1, side) * BRICK, ids::EMBER);
        let blocks = (0..side * side).map(|i| (IVec3::new(i % side, 0, i / side), 0));
        let mut fire = Fire::from_blocks(blocks.collect());
        let all = fire.len();
        let shares: Vec<usize> = (0..EVERY_TICKS)
            .map(|k| {
                let had = fire.len();
                let cs = fire.turn(&mut w, 60 + k, &Weather::default());
                assert_eq!(cs.bricks.len(), had - fire.len(), "what burned up is gone");
                had - fire.len()
            })
            .collect();
        assert!(fire.is_empty() && shares.iter().all(|&n| 3 * n < all), "{shares:?} of {all}");
    }

    /// What is noted down as alight holds every brick that is, whoever set
    /// it alight: a spreading fire, a player, a save.
    #[test]
    fn every_burning_brick_is_noted() {
        let all_noted = |sim: &Sim| {
            let hot = crate::material::glows().into_iter().filter(|m| m.flame > 0.0).map(|m| m.id).collect::<Vec<_>>();
            let bricks = sim.world.chunk_coords().flat_map(|c| (0..64).map(move |i| c * 4 + IVec3::new(i % 4, i / 4 % 4, i / 16)));
            let alight: Vec<IVec3> = bricks.filter(|&b| sim.world.brick(b).is_some_and(|k| bits::any(&k.bits_where(&|m| hot.contains(&m))))).collect();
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
