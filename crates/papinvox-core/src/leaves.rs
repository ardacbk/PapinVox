//! Leaves that have come off: each drifts down through the air, lies where it
//! lands and is part of the land from then on.
//!
//! A leaf on its way is a few numbers: where it came off, where it will land
//! and when. Both are known as soon as it lets go, so that it costs nothing
//! while it falls, a save keeps it, and whoever draws it brings it exactly to
//! the place where its cells will be. It looks again when it gets there: if
//! the ground has gone, it falls on.

use crate::bits::{Bits, NONE};
use crate::fasthash::FastMap;
use crate::material::{blocks_ray, is_empty, is_foliage, is_water};
use crate::rng::{hash2, unit};
use crate::sim::TICK_HZ;
use crate::world::{Brick, MaterialId, Near, Patch, World, AIR, BRICK, CHUNK};
use crate::VOXEL_M;
use glam::{IVec3, Vec3};
use std::collections::BTreeMap;

/// So many cells of a crown come down as one leaf: they stood apart up there,
/// and lie flat on each other down here.
const CELLS_A_LEAF: u32 = 16;
/// The most that let go in a tick, and that are in the air at once.
const MOST_A_TICK: usize = 640;
const MOST: usize = 24_000;
/// How fast they sink, m/s, the slowest and the fastest.
const SINKS: (f32, f32) = (0.85, 1.5);
/// How much of the wind takes them along, and how far they stray without
/// any, m/s.
const TAKEN: f32 = 0.5;
const STRAYS: f32 = 0.45;
/// Those that come down in the same chunk do so every so many ticks together:
/// what is drawn of it is made anew for all of them at once. The chunks take
/// turns, so that no tick has all of them.
const TOGETHER: u64 = 3;
/// One that meets no ground within so many seconds is gone with the wind.
const LOST_S: f32 = 14.0;
/// Leaves lie on each other so many cells deep; more are pressed flat.
const DEEP: i32 = 3;
/// A leaf hangs over a step of the ground up to so high, cells.
const STEP: i32 = 3;

/// The cells of a leaf that lies flat, by the lowest bits of its seed
/// (particles.wgsl `LEAF_CELLS`).
const SHAPES: [[(i32, i32); 4]; 4] =
    [[(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 0), (1, 0), (2, 0), (1, 1)], [(0, 0), (0, 1), (0, 2), (1, 1)], [(0, 0), (1, 0), (1, 1), (2, 1)]];

/// Where a leaf ends up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// On the ground, as cells of it.
    Lies,
    /// On the water.
    Floats,
    /// The wind takes it out of sight.
    Away,
}

/// A leaf in the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leaf {
    /// Counts up over the run.
    pub id: u64,
    pub material: MaterialId,
    /// From where to where, global cells: the middle of its first cell.
    pub from: Vec3,
    pub to: Vec3,
    /// The ticks when it came off and when it gets there.
    pub since: u64,
    pub lands: u64,
    pub end: End,
}

impl Leaf {
    /// What its shape and the way it tumbles go by, 14 bits.
    pub fn seed(&self) -> u32 {
        hash2(self.id as u32, (self.id >> 32) as i32, 0x1eaf) & 0x3FFF
    }

    /// Which of [`SHAPES`] it has.
    fn shape(&self) -> usize {
        (self.seed() & 3) as usize
    }

    /// Cells a second.
    pub fn velocity(&self) -> Vec3 {
        (self.to - self.from) * (TICK_HZ as f32 / (self.lands - self.since).max(1) as f32)
    }

    /// Where it is at `tick`, but for its tumbling.
    pub fn at(&self, tick: u64) -> Vec3 {
        let t = (tick.saturating_sub(self.since)) as f32 / (self.lands - self.since).max(1) as f32;
        self.from.lerp(self.to, t.min(1.0))
    }
}

/// Leaves that let go together: round where, global cells, how far to every
/// side, what of, and how many cells of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tuft {
    pub at: Vec3,
    pub round: f32,
    pub material: MaterialId,
    pub cells: u32,
}

/// All the leaves in the air, in the order in which they came off.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Leaves {
    air: Vec<Leaf>,
    next: u64,
}

/// What a leaf on its way down meets in a cell.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Meets {
    Nothing,
    Ground,
    Water,
}

fn meets(m: MaterialId) -> Meets {
    if is_water(m) {
        Meets::Water
    } else if blocks_ray(m) && !is_foliage(m) {
        Meets::Ground
    } else {
        // (it finds its way through the leaves of a crown)
        Meets::Nothing
    }
}

/// Where what goes from `from` at `v` cells a second gets to within `most`
/// seconds: when, and whether it is ground. None: nowhere.
fn falls(world: &World, from: Vec3, v: Vec3, most: f32) -> Option<(f32, Meets)> {
    let fast = v.abs().max_element().max(1e-3);
    let mut t = 0.0;
    while t < most {
        let p = from + v * t;
        let c = p.floor().as_ivec3();
        let b = c.div_euclid(IVec3::splat(BRICK));
        let clear = match world.brick(b)? {
            Brick::Empty => true,
            Brick::Uniform(m) => match meets(*m) {
                Meets::Nothing => true,
                other => return Some((t, other)),
            },
            _ => false,
        };
        if clear {
            // to where it leaves the brick
            let (lo, hi) = ((b * BRICK).as_vec3(), ((b + 1) * BRICK).as_vec3());
            let out = (0..3).filter(|&a| v[a] != 0.0).map(|a| (if v[a] > 0.0 { hi[a] - p[a] } else { lo[a] - p[a] }) / v[a]);
            t += out.fold(f32::MAX, f32::min).max(0.0) + 0.02 / fast;
            continue;
        }
        match meets(world.material(c)) {
            Meets::Nothing => t += 1.0 / fast,
            other => return Some((t, other)),
        }
    }
    None
}

/// The first tick from `tick` on when leaves come down in the chunk at `to`.
fn its_turn(to: Vec3, tick: u64) -> u64 {
    let c = to.floor().as_ivec3().div_euclid(IVec3::splat(CHUNK));
    let turn = u64::from(hash2(c.x as u32, c.y, c.z)) % TOGETHER;
    (tick + TOGETHER - turn).next_multiple_of(TOGETHER) + turn - TOGETHER
}

/// The land where a leaf is to lie: what is in the four columns of its cells,
/// from so far over where it got to down to as deep as leaves lie. To read it
/// is most of the work, and each leaf has its own.
struct Under {
    top: i32,
    columns: [[MaterialId; Under::HIGH as usize]; 4],
}

impl Under {
    const HIGH: i32 = 2 * STEP + 1 + DEEP;

    fn of(near: &mut Near, l: &Leaf) -> Self {
        let at = l.to.floor().as_ivec3();
        let top = at.y + STEP;
        let column = |(dx, dz)| std::array::from_fn(|k| near.material(IVec3::new(at.x + dx, top - k as i32, at.z + dz)));
        Self { top, columns: SHAPES[l.shape()].map(column) }
    }

    fn at(&self, column: usize, y: i32) -> MaterialId {
        self.columns[column][(self.top - y) as usize]
    }
}

impl Leaves {
    /// Those in the air, the ones that came off last at the end.
    pub fn air(&self) -> &[Leaf] {
        &self.air
    }

    pub fn is_empty(&self) -> bool {
        self.air.is_empty()
    }

    /// These let go at `tick`, in the wind that `wind` tells, m/s.
    pub(crate) fn let_go(&mut self, world: &World, tufts: &[Tuft], wind: impl Fn(Vec3) -> Vec3, tick: u64) {
        let many = |t: &Tuft| t.cells.div_ceil(CELLS_A_LEAF);
        let all: usize = tufts.iter().map(|t| many(t) as usize).sum();
        let room = MOST_A_TICK.min(MOST.saturating_sub(self.air.len()));
        // (of more than there is room for the same share of each)
        let share = (room as f32 / all.max(1) as f32).min(1.0);
        let mut owed = 0.5;
        let mut off = vec![];
        for t in tufts {
            owed += many(t) as f32 * share;
            let air = if owed >= 1.0 { wind(t.at) } else { Vec3::ZERO };
            while owed >= 1.0 {
                owed -= 1.0;
                let h = hash2(self.next as u32, (self.next >> 32) as i32, 0x0ff);
                let r = |k: i32| unit(hash2(h, k, 7)) * 2.0 - 1.0;
                let from = t.at + Vec3::new(r(0), r(1), r(2)) * t.round;
                off.push((self.next, from, t.material, air));
                self.next += 1;
            }
        }
        self.air.extend(
            crate::crew::batches(&off, |some| some.iter().filter_map(|&(id, from, m, air)| Leaf::off(world, id, from, m, air, tick)).collect::<Vec<_>>())
                .into_iter()
                .flatten(),
        );
    }
}

impl Leaf {
    /// One lets go at `from`; None where there is no air for it.
    fn off(world: &World, id: u64, mut from: Vec3, material: MaterialId, wind: Vec3, tick: u64) -> Option<Self> {
        let h = hash2(id as u32, (id >> 32) as i32, 0xfa11);
        let r = |k: i32| unit(hash2(h, k, 3));
        // one that was pressed into the ground is thrown up out of it
        let inside = |p: Vec3| meets(world.material(p.floor().as_ivec3())) == Meets::Ground;
        if inside(from) {
            let up = (1..=2 * crate::RES * 10).find(|&k| !inside(from + Vec3::Y * k as f32));
            let up = up?;
            from.y += up as f32 + r(4) * 0.5 / VOXEL_M;
            if inside(from) {
                return None;
            }
        }
        let strays = Vec3::new(r(0) - 0.5, 0.0, r(1) - 0.5) * (2.0 * STRAYS);
        let sinks = SINKS.0 + (SINKS.1 - SINKS.0) * r(2);
        // (a whirlwind lifts it)
        let v = (wind * TAKEN + strays - Vec3::Y * sinks) / VOXEL_M;
        let ticks = |s: f32| ((s * TICK_HZ as f32) as u64).clamp(2, 1 << 12);
        let (to, lands, end) = match falls(world, from, v, LOST_S) {
            Some((t, met)) => {
                // (the middle of the last cell that it had to itself)
                let last = (from + v * (t - 1.0 / v.abs().max_element()).max(0.0)).floor() + 0.5;
                (last, tick + ticks(t), if met == Meets::Water { End::Floats } else { End::Lies })
            }
            None => (from + v * LOST_S, tick + ticks(LOST_S), End::Away),
        };
        let lands = if end == End::Lies { its_turn(to, lands) } else { lands };
        Some(Leaf { id, material, from, to, since: tick, lands, end })
    }
}

impl Leaves {
    /// Those that get there at `tick` lie down: what that makes of the land.
    pub(crate) fn come_down(&mut self, world: &World, tick: u64) -> Vec<Patch> {
        if !self.air.iter().any(|l| l.lands <= tick) {
            return vec![];
        }
        let mut down: Vec<Leaf> = vec![];
        self.air.retain(|l| {
            if l.lands <= tick {
                down.push(*l);
            }
            l.lands > tick
        });
        down.sort_by_key(|l| (l.to.floor().as_ivec3().div_euclid(IVec3::splat(BRICK)).to_array(), l.id));
        let on_land: Vec<&Leaf> = down.iter().filter(|l| l.end == End::Lies).collect();
        let land = crate::crew::survey(|| Near::new(world), &on_land, |near, l| Under::of(near, l));
        let mut lie: BTreeMap<([i32; 3], MaterialId), Bits> = BTreeMap::new();
        // (and those that came down just before it)
        let mut new: FastMap<IVec3, MaterialId> = Default::default();
        for (l, land) in on_land.into_iter().zip(land) {
            let at = l.to.floor().as_ivec3();
            let shape = SHAPES[l.shape()];
            let is = |new: &FastMap<IVec3, MaterialId>, k: usize, y: i32| {
                let own = new.get(&IVec3::new(at.x + shape[k].0, y, at.z + shape[k].1));
                own.copied().unwrap_or_else(|| land.at(k, y))
            };
            // the ground under it may have gone, or a wall stopped it
            if (0..=STEP).all(|k| is_empty(is(&new, 0, at.y - k))) {
                self.air.extend(Leaf::off(world, self.next, l.to, l.material, Vec3::ZERO, tick));
                self.next += 1;
                continue;
            }
            for (k, (dx, dz)) in shape.into_iter().enumerate() {
                let rests = |y: i32| {
                    let under = is(&new, k, y - 1);
                    is(&new, k, y) == AIR && !is_empty(under) && !is_water(under)
                };
                let Some(y) = (at.y - STEP..=at.y + STEP).rev().find(|&y| rests(y)) else { continue };
                if (1..=DEEP).all(|d| is_foliage(is(&new, k, y - d))) {
                    continue;
                }
                let c = IVec3::new(at.x + dx, y, at.z + dz);
                new.insert(c, l.material);
                let (b, p) = (c.div_euclid(IVec3::splat(BRICK)), c.rem_euclid(IVec3::splat(BRICK)));
                lie.entry((b.to_array(), l.material)).or_insert(NONE)[p.z as usize] |= 1 << (p.x + BRICK * p.y);
            }
        }
        lie.into_iter().map(|((b, material), cells)| Patch { brick: IVec3::from_array(b), cells, material }).collect()
    }

    pub(crate) fn digest(&self) -> u64 {
        self.air.iter().fold(self.next, |h, l| {
            let at = l.from.to_array().into_iter().chain(l.to.to_array()).fold(0u64, |h, v| h.rotate_left(11) ^ u64::from(v.to_bits()));
            h.rotate_left(9) ^ l.id ^ l.lands.rotate_left(32) ^ at.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        })
    }

    pub(crate) fn put(&self, o: &mut crate::save::Out) {
        o.u64(self.next);
        o.list(&self.air, |o, l| {
            o.u64(l.id);
            o.u16(l.material);
            o.vec3(l.from);
            o.vec3(l.to);
            o.u64(l.since);
            o.u64(l.lands);
            o.u8(l.end as u8);
        });
    }

    pub(crate) fn get(i: &mut crate::save::In, tick: u64) -> Result<Self, String> {
        let next = i.u64()?;
        let air = i.list(51, |i| {
            let (id, material, from, to) = (i.u64()?, i.u16()?, i.vec3()?, i.vec3()?);
            let (since, lands) = (i.u64()?, i.u64()?);
            let end = [End::Lies, End::Floats, End::Away].into_iter().nth(i.u8()?.into());
            let end = end.filter(|_| from.is_finite() && to.is_finite() && since <= tick && (tick..=tick + (1 << 13)).contains(&lands) && id < next);
            Ok(Leaf { id, material, from, to, since, lands, end: end.ok_or("corrupt leaf in save")? })
        })?;
        Ok(Self { air, next })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{DIRT, LEAVES, WATER};
    use crate::scene::dm;
    use crate::sim::Sim;

    fn yard() -> World {
        let mut w = World::with_chunks(dm(2, 2, 2));
        w.fill_box(IVec3::ZERO, dm(64, 8, 64), DIRT);
        w
    }

    fn lying(w: &World) -> usize {
        w.material_counts().get(&LEAVES).copied().unwrap_or(0) as usize
    }

    /// Leaves let go over flat ground drift down, lie on it where they were
    /// said to land, and stay. Dug away under them, they fall on.
    #[test]
    fn a_leaf_lands_where_it_was_to_and_stays() {
        let mut sim = Sim::new(yard());
        let tuft = Tuft { at: dm(32, 30, 32).as_vec3(), round: 20.0, material: LEAVES, cells: 40 * CELLS_A_LEAF };
        sim.let_leaves_go(&[tuft]);
        let all = sim.leaves.air().to_vec();
        assert!((38..=42).contains(&all.len()), "{}", all.len());
        assert!(all.iter().all(|l| l.end == End::Lies && (l.to.y - 8.5 * crate::RES as f32 * 1.0).abs() < crate::RES as f32));
        let last = all.iter().map(|l| l.lands).max().unwrap();
        let slow = (22.0 * 0.1 / SINKS.0 + 0.5) * TICK_HZ as f32;
        assert!(last - sim.tick > TICK_HZ.into() && last - sim.tick < slow as u64, "they take {} ticks", last - sim.tick);
        while sim.tick <= last {
            sim.step();
        }
        assert!(sim.leaves.is_empty());
        let down = lying(&sim.world);
        assert!((130..=168).contains(&down), "{down} cells of 40 leaves");
        for l in &all {
            let at = l.to.floor().as_ivec3();
            assert!((-1..=1).any(|k| sim.world.material(at + IVec3::Y * k) == LEAVES), "{l:?}");
        }
        for _ in 0..600 {
            sim.step();
        }
        assert_eq!(lying(&sim.world), down, "they lie there");
    }

    /// On its way when the ground goes, a leaf falls on to what is there now.
    #[test]
    fn a_leaf_falls_on_when_the_ground_has_gone() {
        let mut sim = Sim::new(yard());
        sim.let_leaves_go(&[Tuft { at: dm(32, 12, 32).as_vec3(), round: 0.0, material: LEAVES, cells: 4 * CELLS_A_LEAF }]);
        sim.submit(crate::sim::Command::Edit { op_id: 1, shape: crate::world::EditShape::Box { min: dm(20, 3, 20), max: dm(44, 9, 44) }, material: AIR });
        for _ in 0..600 {
            sim.step();
        }
        assert!(sim.leaves.is_empty());
        let (lo, hi) = (dm(16, 3, 16), dm(48, 4, 48));
        let floor = (lo.z..hi.z).flat_map(|z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| IVec3::new(x, y, z))));
        let on_floor = floor.filter(|&c| sim.world.material(c) == LEAVES).count();
        assert!(on_floor >= 12, "{on_floor} cells down there");
    }

    #[test]
    fn a_leaf_on_water_leaves_no_cells() {
        let mut w = yard();
        w.fill_box(dm(8, 4, 8), dm(56, 8, 56), WATER);
        let mut sim = Sim::new(w);
        sim.let_leaves_go(&[Tuft { at: dm(32, 14, 32).as_vec3(), round: 4.0, material: LEAVES, cells: 10 * CELLS_A_LEAF }]);
        assert!(sim.leaves.air().iter().all(|l| l.end == End::Floats));
        for _ in 0..240 {
            sim.step();
        }
        assert!(sim.leaves.is_empty() && lying(&sim.world) == 0);
    }
}
