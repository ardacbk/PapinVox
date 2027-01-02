//! What becomes of a tree that came loose: it tips over away from the blow
//! and clears the crowns around it. Its limbs break where the ground asks too
//! much of them ([`crate::strain`]). The crash shakes some of its leaves off,
//! the rest wilt on the twigs and come down by and by ([`crate::leaves`]), and
//! the twigs it leaves behind rot away.
//!
//! All of it is simulation state driven by the fixed tick: a felling plays
//! out the same in a replay and after a save.

use crate::bits::{count, kinds, or, Bits, NONE};
use crate::body::VoxelBody;
use crate::fasthash::FastMap;
use crate::material::ids::{BEAM_X, BEAM_Z, PLANKS, POST};
use crate::material::is_foliage;
use crate::rng::hash2;
use crate::sim::TICK_HZ;
use crate::world::{MaterialId, World, AIR, BRICK};
use glam::{IVec3, Vec3};

/// A felled tree on its way down, and the shedding of its leaves after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fall {
    /// Which way it goes (horizontal, unit length).
    pub dir: Vec3,
    /// The middle of its foot, in its own cells.
    pub foot: Vec3,
    /// Height of the stump it stands on (global cells).
    pub stump: f32,
    /// The tick it came loose.
    pub since: u64,
    /// The tick it came to lie, 0 while it is falling.
    pub down: u64,
    /// Leaves lost so far, in thousandths.
    pub shed: u16,
    /// How its limbs feel that it is held and stopped, m/s² and rad/s² in its
    /// frame.
    pub felt: (Vec3, Vec3),
}

/// Wood as it grows, not worked into posts and planks.
pub fn grown(m: MaterialId) -> bool {
    is_foliage(m) || (crate::field::timber(m) && !matches!(m, PLANKS | POST | BEAM_X | BEAM_Z))
}

/// Ticks after which a fall that got nowhere is over.
const GIVE_UP: u64 = 12 * TICK_HZ as u64;
/// Of a thousand leaves so many are torn off on the way down, and so many
/// more shaken off by the crash, within so many ticks. The rest wilts and comes
/// down in the minutes after.
const TORN: u16 = 60;
const SHAKEN: f32 = 300.0;
const SHAKE_TICKS: f32 = 1.5 * TICK_HZ as f32;
const WILT_TICKS: f32 = 240.0 * TICK_HZ as f32;
/// Small pieces lose so many thousandths of their leaves at a time.
const FLURRY: u16 = 16;
/// From the crash on leaves that were pressed into the ground come off, as the
/// crown settles and its limbs give way: one brick in so many is looked at in
/// a tick, and those of a small piece every so many ticks.
const PRESSED: u32 = 32;
const PRESSED_EVERY: u32 = 4;
/// A crown with this share of its leaves and twigs pressed into the ground
/// carries the tree, and how fast it stops what goes into it, all of it, 1/s.
const CARRIES: f32 = 0.3;
const STOPS: f32 = 22.0;
/// About so many bricks are looked at for that.
const FELT_BY: u32 = 512;
/// What presses on a crown is added up for cubes of so many bricks.
const PRESSED_BRICKS: i32 = 5;
/// A piece of so many cells is none of the small ones.
const MANY: usize = 1 << 18;
/// Every so many ticks it is seen to what snaps in the ground, and a twig is
/// worth a break that is so large, cells.
const SNAPS_EVERY: u64 = 5;
const TWIG_CELLS: u32 = 300;
/// No more go at once when so many cells have snapped; the others do the next
/// time. (The 500 that a lime comes down on are 130 parts, and took 33 ms of
/// one tick.)
const SNAP_AT_ONCE: usize = 128;
/// Largest piece of grown wood that rots away, in m³ (a branch as thick as
/// an arm and two metres long), and the ticks it has to lie still for it.
const TWIG_M3: f32 = 0.03;
const ROT_TICKS: u32 = 90 * TICK_HZ;

/// A limb gives way, and springs back, about this fast, seconds (one and a
/// half times to and fro in a second). What is over sooner, as the jolt with
/// which a trunk comes down on its stump, it takes up without bearing it all.
const SPRINGS_S: f32 = 0.1;

impl Fall {
    /// It is held up against its weight and no more.
    pub const STANDS: (Vec3, Vec3) = (Vec3::new(0.0, crate::physics::GRAVITY_MS2, 0.0), Vec3::ZERO);

    /// It was held and stopped like this in a tick.
    pub(crate) fn feel(&mut self, (along, about): (Vec3, Vec3)) {
        let share = 1.0 - (-crate::sim::DT as f32 / SPRINGS_S).exp();
        self.felt.0 += (along - self.felt.0) * share;
        self.felt.1 += (about - self.felt.1) * share;
    }

    /// Is it still on its way down?
    pub fn falling(&self) -> bool {
        self.down == 0
    }

    /// The way to go: along `wish` (the blow, or the way the tree leans),
    /// turned aside where another trunk stands in that way.
    pub fn choose(world: &World, foot: Vec3, height: f32, wish: Vec3) -> Vec3 {
        let m = 1.0 / crate::VOXEL_M;
        let wish = wish.with_y(0.0).normalize_or(Vec3::X);
        let wood = |p: Vec3| crate::field::timber(world.material(p.floor().as_ivec3()));
        let blocked = |dir: Vec3| {
            let side = dir.cross(Vec3::Y);
            let mut hits = 0.0;
            let mut s = 1.5 * m;
            while s < height * 1.6 {
                let hit = [-0.45, 0.0, 0.45].iter().any(|w| {
                    let p = foot + dir * s + side * (w * m);
                    [0.8, 1.6, 2.4].iter().filter(|h| wood(p + Vec3::Y * (**h * m))).count() >= 2
                });
                if hit {
                    // a trunk close by stops the fall sooner than one at the top's end
                    hits += 1.6 - s / height;
                }
                s += 0.25 * m;
            }
            hits
        };
        let mut best = (f32::MAX, wish);
        for a in [0.0f32, 14.0, -14.0, 28.0, -28.0, 45.0, -45.0, 65.0, -65.0, 90.0, -90.0] {
            let dir = glam::Quat::from_rotation_y(a.to_radians()) * wish;
            let cost = blocked(dir) + a.abs() / 60.0;
            if cost < best.0 - 1e-4 {
                best = (cost, dir);
            }
        }
        best.1
    }
}

impl VoxelBody {
    /// How far it has tipped from upright, in radians.
    pub fn tilt(&self) -> f32 {
        (self.rot * Vec3::Y).y.clamp(-1.0, 1.0).acos()
    }

    /// What comes off a piece of a felled tree at `tick`: the leaves that are
    /// in the ground, and those whose turn it is to be shaken off or to
    /// wilt. Every brick has its own turn, so the crown thins out all over.
    /// Returns the (middle, leaf, cells) of each brick, local.
    pub(crate) fn lose(&mut self, world: &World, tick: u64) -> Vec<(Vec3, MaterialId, u32)> {
        let Some(mut f) = self.fall else { return vec![] };
        let to = shed_at(&f, tick);
        // (all of it at once: what its collider, its picture and the water are
        // to follow is a brick in so many)
        let due = if sheds(self, &f, to) { u32::from(f.shed)..u32::from(to) } else { 0..0 };
        let every = if self.solid > MANY { 1 } else { PRESSED_EVERY };
        let (round, now) = (PRESSED / every, tick + self.id);
        let presses = presses(self, &f) && now.is_multiple_of(every.into());
        if !due.is_empty() {
            f.shed = to;
        }
        self.fall = (f.shed < 1000).then_some(f);
        if due.is_empty() && !presses {
            return vec![];
        }
        let now = (now / u64::from(every)) as u32 % round;
        let (pos, rot) = (self.pos, self.rot);
        // (by its place in the pattern: that stays when a limb breaks off)
        let part = self.pattern.div_euclid(IVec3::splat(BRICK));
        let turn = |b: IVec3| (hash2(hash2(0x71ee, b.x, b.y), b.z, 0x1eaf) >> 8) % 1000;
        let in_ground = |b: IVec3| {
            let middle = pos + rot * ((b * BRICK).as_vec3() + BRICK as f32 * 0.5);
            crate::material::blocks_player(world.material(middle.floor().as_ivec3()))
        };
        self.lose_leaves(|b| due.contains(&turn(b + part)) || (presses && (hash2(b.x as u32, b.y, b.z) >> 8) % round == now && in_ground(b)))
    }

    /// The leaves of the bricks whose turn it is: the (middle, leaf, cells) of
    /// each brick, local, and the cells.
    #[allow(clippy::type_complexity)]
    pub(crate) fn tufts(&self, its_turn: impl Fn(IVec3) -> bool + Sync + Send) -> (Vec<(Vec3, MaterialId, u32)>, Vec<(IVec3, Bits)>) {
        let of = |b: &IVec3| {
            if !its_turn(*b) || crate::bits::less(&self.cells.mask(*b), &self.wood(*b)) == NONE {
                return None;
            }
            let cells = self.cells.brick(b * BRICK)?;
            let (mut all, mut most) = (NONE, (0, AIR));
            for (m, own) in kinds(cells).filter(|k| is_foliage(k.0)) {
                all = or(&all, &own);
                most = most.max((count(&own), m));
            }
            let leaf = ((b * BRICK).as_vec3() + Vec3::splat(BRICK as f32 * 0.5), most.1, count(&all) as u32);
            (most.0 > 0).then_some((leaf, (*b, all)))
        };
        let places: Vec<IVec3> = self.cells.places().collect();
        let found = crate::crew::heaps(&places, |some| some.iter().filter_map(of).collect::<Vec<_>>());
        found.into_iter().flatten().unzip()
    }

    pub(crate) fn lose_leaves(&mut self, its_turn: impl Fn(IVec3) -> bool + Sync + Send) -> Vec<(Vec3, MaterialId, u32)> {
        let (out, gone) = self.tufts(its_turn);
        // a tuft without any wood stays what it is
        if gone.is_empty() || gone.iter().map(|g| count(&g.1)).sum::<usize>() >= self.solid {
            return vec![];
        }
        self.drop_cells(&gone);
        out
    }

    /// What a crown that comes down on the ground does to its tree: its leaves
    /// and fine twigs, too thin to collide with anything, are crushed and take
    /// up the fall. Where that is, cells of it, and with how many newtons, in
    /// its frame: one place for every so many centimetres of the crown.
    pub(crate) fn cushion(&self, world: &World) -> Vec<(Vec3, Vec3)> {
        let middle = self.com_world();
        let mut all = 0;
        let mut pressed: std::collections::BTreeMap<[i32; 3], (Vec3, Vec3, f32)> = Default::default();
        let one_in = (self.cells.places().len() as u32 / FELT_BY).max(1);
        for b in self.cells.places().filter(|b| hash2(b.x as u32, b.y, b.z).is_multiple_of(one_in)) {
            all += 1;
            let p = self.middle_of(b);
            if !crate::material::blocks_player(world.material(p.floor().as_ivec3())) {
                continue;
            }
            if crate::bits::less(&self.cells.mask(b), &self.wood(b)) == NONE {
                continue;
            }
            let r = (p - middle) * crate::VOXEL_M;
            let push = Vec3::Y * (crate::physics::GRAVITY_MS2 / CARRIES) - (self.linvel + self.angvel.cross(r)) * STOPS;
            let of = pressed.entry(b.div_euclid(IVec3::splat(PRESSED_BRICKS)).to_array()).or_default();
            *of = (of.0 + (b * BRICK).as_vec3() + BRICK as f32 * 0.5, of.1 + push, of.2 + 1.0);
        }
        let (each, back) = (self.mass.mass_kg / all.max(1) as f32, self.rot.inverse());
        pressed.into_values().map(|(at, push, n)| (at / n, back * push * each)).collect()
    }

    /// Is most of this piece of a tree in the ground?
    fn buried(&self, world: &World) -> bool {
        let (mut all, mut under) = (0, 0);
        for (b, _) in self.cells.masks() {
            all += 1;
            under += u32::from(crate::material::blocks_player(world.material(self.middle_of(b).floor().as_ivec3())));
        }
        2 * under > all
    }

    /// Does this twig that broke off go to pieces right away: it is small, and
    /// was crushed into the ground?
    pub(crate) fn crushed(&self, world: &World) -> bool {
        self.crushes() && self.buried(world)
    }

    /// Is it a twig that goes to pieces when it is pressed into the ground? (A
    /// trunk that rolls over one does that later on.)
    pub(crate) fn crushes(&self) -> bool {
        self.fall.is_some_and(|f| !f.falling()) && self.rots()
    }

    fn small(&self) -> bool {
        let leaves = self.material_counts().into_iter().filter(|c| is_foliage(c.0)).map(|c| c.1).sum::<u64>();
        (self.solid as u64 - leaves) as f32 * crate::VOXEL_M.powi(3) <= TWIG_M3
    }

    /// Where the middle of this brick of it is.
    fn middle_of(&self, b: IVec3) -> Vec3 {
        self.pos + self.rot * ((b * BRICK).as_vec3() + Vec3::splat(BRICK as f32 * 0.5))
    }

    /// Twigs too thin to hold the tree up go into the ground with it, and snap
    /// where they do: the cells that part them from it.
    pub(crate) fn snapped_twigs(&self, world: &World) -> Vec<(IVec3, MaterialId)> {
        let in_ground = |b: &IVec3| crate::material::blocks_player(world.material(self.middle_of(*b).floor().as_ivec3()));
        let thin = |n: u32| (1..(BRICK * BRICK * BRICK / 2) as u32).contains(&n);
        let places: Vec<IVec3> = self.cells.places().collect();
        let of = |b: &IVec3| in_ground(b).then(|| self.wood(*b)).filter(|w| thin(count(w) as u32)).map(|w| (*b, w));
        let found = crate::crew::heaps(&places, |some| some.iter().filter_map(of).collect::<Vec<_>>()).concat();
        // which twig each of them is of
        let mut left: FastMap<IVec3, Bits> = found.iter().copied().collect();
        let mut of: FastMap<IVec3, usize> = FastMap::default();
        let mut snaps: Vec<(u32, Vec<IVec3>)> = vec![];
        for (k, (at, own)) in found.into_iter().enumerate() {
            if left.remove(&at).is_none() {
                continue;
            }
            let (mut twig, mut next) = (vec![(at, own)], 0);
            of.insert(at, k);
            while let Some(&(b, _)) = twig.get(next) {
                next += 1;
                for d in (-1..=1).flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| IVec3::new(x, y, z)))) {
                    if let Some(w) = left.remove(&(b + d)) {
                        twig.push((b + d, w));
                        of.insert(b + d, k);
                    }
                }
            }
            if twig.iter().map(|t| count(&t.1) as u32).sum::<u32>() < TWIG_CELLS {
                continue;
            }
            let mut out = vec![];
            for (b, own) in twig {
                for (axis, way) in (0..3).flat_map(|a| [(a, 1), (a, -1)]) {
                    let mut to = IVec3::ZERO;
                    to[axis] = way;
                    if of.get(&(b + to)) == Some(&k) {
                        continue;
                    }
                    let beside = self.wood(b + to);
                    let last = |c: &IVec3| if way > 0 { c[axis] == BRICK - 1 } else { c[axis] == 0 };
                    let held = |c: &IVec3| {
                        let q = (*c + to).rem_euclid(IVec3::splat(BRICK));
                        beside[q.z as usize] >> (q.x + BRICK * q.y) & 1 != 0
                    };
                    out.extend(crate::bits::cells(own).filter(|c| last(c) && held(c)).map(|c| b * BRICK + c));
                }
            }
            if !out.is_empty() {
                // (some all over the crown, not those on one side of it first)
                snaps.push((hash2(at.x as u32, at.y, at.z), out));
            }
        }
        snaps.sort_by_key(|s| s.0);
        let mut out: Vec<IVec3> = vec![];
        for (_, snapped) in snaps {
            if out.len() < SNAP_AT_ONCE {
                out.extend(snapped);
            }
        }
        out.sort_unstable_by_key(|c| (c.z, c.y, c.x));
        out.dedup();
        out.into_iter().map(|c| (c, self.get(c))).collect()
    }

    /// Is it a tree on its way down?
    pub fn falls(&self) -> bool {
        self.fall.is_some_and(|f| f.falling())
    }

    /// Does this piece rot away when left lying: small, and grown wood only?
    pub(crate) fn rots(&self) -> bool {
        self.small() && self.material_counts().into_keys().all(grown)
    }
}

/// How much of its leaves a tree has lost, in thousandths.
pub(crate) fn shed_at(f: &Fall, tick: u64) -> u16 {
    if f.falling() {
        return ((tick - f.since) / 3).min(TORN.into()) as u16;
    }
    let ticks = (tick - f.down) as f32;
    let rest = 1.0 - (ticks / SHAKE_TICKS).min(1.0);
    let shaken = f32::from(TORN) + SHAKEN * (1.0 - rest * rest);
    let wilted = (1000.0 - f32::from(TORN) - SHAKEN) * (ticks / WILT_TICKS).min(1.0);
    f.shed.max((shaken + wilted).ceil() as u16)
}

/// A tree that fell like this has come apart: what has its foot goes on
/// falling, what broke off is down. Both go on losing their leaves.
pub(crate) fn go_on(parts: &mut [VoxelBody], f: Fall, foot: Vec3, tick: u64) {
    let has_foot = |p: &VoxelBody| p.material_near(foot, 2 * crate::RES).is_some_and(|m| !is_foliage(m));
    let heaviest = (0..parts.len()).max_by(|&a, &b| parts[a].mass.mass_kg.total_cmp(&parts[b].mass.mass_kg));
    let main = parts.iter().position(has_foot).or(heaviest);
    for (i, p) in parts.iter_mut().enumerate() {
        let down = if f.falling() && main != Some(i) { tick.max(1) } else { f.down };
        p.fall = Some(Fall { foot: p.to_local(foot), down, ..f });
    }
}

/// Is it worth it to take the leaves off that are due by now?
pub(crate) fn sheds(b: &VoxelBody, f: &Fall, to: u16) -> bool {
    to > f.shed && (b.solid > MANY || to >= f.shed + FLURRY || to >= 1000)
}

/// Is the crown of this tree what it comes down on, or lies on until it has
/// come to rest? (When that held it up for four seconds only, the trunk fell
/// once more then, and rocked on its limbs for as long again.)
pub(crate) fn lies_on_crown(b: &VoxelBody) -> bool {
    !b.sleeping && b.bedded.is_none() && b.tilt() > 0.5
}

/// Is it time to look for twigs that snap in the ground?
pub(crate) fn snaps(b: &VoxelBody, tick: u64) -> bool {
    tick.is_multiple_of(SNAPS_EVERY) && lies_on_crown(b)
}

/// May it press leaves into the ground? For as long as it does not lie still:
/// a trunk that rolls over a tuft that came down long ago does so too.
fn presses(b: &VoxelBody, f: &Fall) -> bool {
    !f.falling() && !b.sleeping && b.bedded.is_none() && !rests(b)
}

/// Is the fall over: it lies and has come to rest, or it never got going?
pub(crate) fn landed(b: &VoxelBody, f: &Fall, tick: u64) -> bool {
    let age = tick - f.since;
    age >= GIVE_UP || (age > 20 && b.tilt() > 0.9 && b.angvel.length() < 0.35)
}

/// The push a falling tree needs this tick, as a change of its spin: none
/// as long as its weight carries it over, enough to get going otherwise.
pub(crate) fn urge(b: &VoxelBody, f: &Fall) -> Vec3 {
    let axis = Vec3::Y.cross(f.dir);
    let tilt = b.tilt();
    if tilt > 1.2 {
        return Vec3::ZERO;
    }
    let want = 0.45 + 0.8 * tilt;
    axis * (want - b.angvel.dot(axis)).clamp(0.0, 0.05)
}

/// Has it lain quiet long enough to be put to sleep?
pub(crate) fn rests(b: &VoxelBody) -> bool {
    b.still >= 3 * TICK_HZ
}

/// Count the ticks a piece has been still for. True when it rots away now.
pub(crate) fn rot(b: &mut VoxelBody) -> bool {
    let still = !b.strays() || (b.linvel.length() < 0.35 && b.angvel.length() < 0.8);
    b.still = if still { (b.still + 1).min(1 << 30) } else { 0 };
    // the cells are looked at when the time is up, and now and then after
    b.still >= ROT_TICKS && b.still.is_multiple_of(ROT_TICKS) && b.rots()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{DIRT, LEAVES, LOG};
    use crate::scene::{block, dm};
    use crate::sim::{Command, Sim};
    use crate::RES;

    /// A trunk of 4 x 4 cells and 40 high with a crown, next to another one
    /// whose crown grows into it (decimetres: 4 m high).
    fn grove() -> World {
        let mut w = World::with_chunks(dm(4, 3, 4));
        w.fill_box(IVec3::ZERO, dm(128, 8, 128), DIRT);
        for x in [60, 70] {
            w.fill_box(dm(x - 6, 38, 54), dm(x + 10, 50, 70), LEAVES);
            w.fill_box(dm(x, 8, 60), dm(x + 4, 48, 64), LOG);
        }
        // a limb of the first grown against the trunk of the second
        w.fill_box(dm(64, 36, 61), dm(70, 37, 62), LOG);
        w
    }

    /// Hew at the first trunk, from its -x side, until it gives way.
    fn fell(sim: &mut Sim, mut each: impl FnMut(&Sim)) {
        for id in 1..400 {
            let mut line = (0..6 * RES).flat_map(|z| (50 * RES..64 * RES).map(move |x| IVec3::new(x, 14 * RES, 59 * RES + z)));
            let at = line.find(|&p| crate::field::timber(sim.world.material(p))).expect("wood to hew");
            sim.submit(Command::Stroke { op_id: id, at, radius: 3 * RES, mode: crate::field::Stroke::Hew { dir: IVec3::new(64, 0, 0) } });
            sim.step();
            each(sim);
            if sim.breaks.contains(&id) {
                return;
            }
        }
        panic!("the trunk never gave way");
    }

    #[test]
    fn a_felled_tree_lies_down_next_to_another() {
        let mut sim = Sim::new(grove());
        let leaves = sim.world.material_counts()[&LEAVES];
        fell(&mut sim, |_| ());
        let mut parted = vec![];
        for _ in 0..40 {
            sim.step();
            parted.append(&mut sim.parted);
        }
        assert!(matches!(parted[..], [(_, true)]), "the cut brought a tree down: {parted:?}");
        let tree = sim.bodies.iter().max_by_key(|b| b.solid).expect("it came loose");
        assert!(tree.solid > 500 * dm(1, 1, 1).element_product() as usize && tree.fall.is_some());
        let id = tree.id;
        for _ in 0..900 {
            sim.step();
        }
        let tree = sim.bodies.iter().find(|b| b.id == id).expect("the log stays");
        assert!(tree.tilt().to_degrees() > 60.0, "tilted {:.0} degrees", tree.tilt().to_degrees());
        assert!(tree.sleeping, "and it lies still");
        assert!(sim.world.material(dm(71, 30, 62)) == LOG, "the other tree stands");
        assert!(sim.world.material_counts()[&LEAVES] < leaves);
    }

    /// The chips of the notch and then the whole trunk count as taken; the
    /// leaves do not, and the trunk counts once.
    #[test]
    fn a_felled_trunk_is_wood_taken() {
        let mut sim = Sim::new(grove());
        let mut wood = 0;
        let tally = |sim: &Sim, wood: &mut i64| {
            // the notch turns some bark and log into pale heartwood: wood all the same
            assert!(sim.taken.iter().all(|&(m, _)| crate::field::timber(m)), "{:?}", sim.taken);
            *wood += sim.taken.iter().map(|t| t.1).sum::<i64>();
        };
        fell(&mut sim, |sim| tally(sim, &mut wood));
        let notch = wood;
        assert!(notch > 0);
        let mut logs = 0;
        for _ in 0..40 {
            sim.step();
            tally(&sim, &mut wood);
            if logs == 0 {
                // (cells are lost later on, where its limbs break)
                logs = sim.bodies.iter().flat_map(|b| b.solid_cells()).filter(|c| !is_foliage(c.1)).count() as i64;
            }
        }
        assert!(logs > 500 * i64::from(dm(1, 1, 1).element_product()));
        assert_eq!(wood - notch, logs, "the trunk, every cell of it once");
    }

    /// Saved half way down, the tree goes on falling and shedding.
    #[test]
    fn a_fall_survives_a_save() {
        let p = crate::gen::GenParams { chunks: dm(4, 3, 4), scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut sim = Sim::new(grove());
        fell(&mut sim, |_| ());
        for _ in 0..70 {
            sim.step();
        }
        let before = sim.bodies.iter().find_map(|b| b.fall).expect("on its way");
        let (mut back, _) = crate::save::read_checkpoint(&crate::save::write_checkpoint(&sim, &p)).unwrap();
        assert_eq!(back.bodies.iter().find_map(|b| b.fall), Some(before));
        for _ in 0..700 {
            back.step();
        }
        assert!(back.bodies.iter().all(|b| b.fall.is_none_or(|f| !f.falling() && f.shed > 300)));
    }

    /// Saved while it topples it goes on exactly as it would have, and saved
    /// while its crown stops it nothing that pushes it just then is lost. (The
    /// contacts are found anew after a load, so it may be off by a hair.)
    #[test]
    fn a_saved_fall_goes_on_as_it_would_have() {
        let p = crate::gen::GenParams { scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut sim = cut_down(crate::flora::Grown::Cherry, 3);
        let save = |sim: &Sim| crate::save::read_checkpoint(&crate::save::write_checkpoint(sim, &p)).unwrap().0;
        let of = |sim: &Sim| sim.bodies.iter().max_by_key(|b| b.solid).map(|b| (b.com_world(), b.rot, b.solid)).expect("the tree");
        let mut topples = None;
        for k in 0..65 {
            if k == 30 {
                topples = Some(save(&sim));
            }
            sim.step();
            if let Some(back) = &mut topples {
                back.step();
                assert_eq!(of(&sim), of(back), "tick {}", sim.tick);
            }
        }
        while !sim.bodies.iter().any(|b| b.fall.is_some() && lies_on_crown(b) && !b.cushion(&sim.world).is_empty()) {
            assert!(sim.tick < 200, "its crown never came down");
            sim.step();
        }
        let mut back = save(&sim);
        // (a limb may come off a tick later: the middle of the tree as it is
        // now, and not of what is left of it)
        let tree = |sim: &Sim| sim.bodies.iter().max_by_key(|b| b.solid).expect("the tree").clone();
        let middle = tree(&sim).to_pattern(tree(&sim).com_world());
        for _ in 0..16 {
            sim.step();
            back.step();
            let ((at, rot), (to, turned)) = [&sim, &back].map(|s| (tree(s).from_pattern(middle), tree(s).rot)).into();
            assert!(at.distance(to) < 1.0 && rot.angle_between(turned) < 0.02, "tick {}: {at} {to}", sim.tick);
        }
    }

    /// A tree as the landscape has them, cut through near the ground.
    fn cut_down(kind: crate::flora::Grown, seed: u32) -> Sim {
        let tree = crate::flora::grown(kind, seed);
        let side = (tree.hi - tree.lo).max_element();
        let base = IVec3::new(side * 3 / 2, 8 * RES, side * 3 / 2);
        let mut w = World::with_chunks((IVec3::new(3 * side, 8 * RES + side + 64, 3 * side) + 31) / 32);
        for &(at, n, m) in &tree.runs {
            w.fill_box(base + at, base + at + IVec3::new(n as i32, 1, 1), m);
        }
        w.fill_box(IVec3::ZERO, IVec3::new(3 * side, 8 * RES, 3 * side), DIRT);
        let mut sim = Sim::new(w);
        // (with the axe, from its -x side)
        let from = base + IVec3::new(-8, 9, 0) * RES;
        let wood = |sim: &Sim, z: i32| (0..16 * RES).map(|x| from + IVec3::new(x, 0, z)).find(|&p| crate::field::timber(sim.world.material(p)));
        for id in 1.. {
            let at = (-3 * RES..3 * RES).filter_map(|z| wood(&sim, z)).min_by_key(|p| (p.x, p.z.abs_diff(base.z))).expect("wood to hew");
            sim.submit(Command::Stroke { op_id: id, at, radius: 3 * RES, mode: crate::field::Stroke::Hew { dir: IVec3::new(64, 0, 0) } });
            sim.step();
            if sim.breaks.contains(&id) {
                break;
            }
        }
        sim
    }

    #[test]
    fn a_cherry_comes_down() {
        comes_down(crate::flora::Grown::Cherry);
    }

    #[test]
    fn a_pine_comes_down() {
        comes_down(crate::flora::Grown::Pine);
    }

    #[test]
    fn a_birch_comes_down() {
        comes_down(crate::flora::Grown::Birch);
    }

    #[test]
    fn a_lime_comes_down() {
        comes_down(crate::flora::Grown::Lime);
    }

    /// A tree that topples is whole until it strikes: the jolt with which it
    /// comes down on its stump shakes no limb off. Then its limbs break, and
    /// its leaves drift down and lie about. They are not just gone.
    fn comes_down(kind: crate::flora::Grown) {
        let mut sim = cut_down(kind, 3);
        let foliage = |sim: &Sim| sim.world.material_counts().iter().filter(|c| is_foliage(*c.0)).map(|c| c.1).sum::<u64>();
        let leaves = |b: &VoxelBody| b.material_counts().iter().filter(|c| is_foliage(*c.0)).map(|c| c.1).sum::<u64>();
        let wood = |b: &VoxelBody| b.solid as u64 - leaves(b);
        let (mut whole, mut before, mut struck, mut flew, mut worst) = ((0, 0), 0, None, 0, 0.0f64);
        for k in 0..300 {
            while sim.waits_for().is_some() {
                std::thread::yield_now();
            }
            let t = std::time::Instant::now();
            sim.step();
            worst = worst.max(t.elapsed().as_secs_f64() * 1e3);
            let Some(tree) = sim.bodies.iter().max_by_key(|b| b.solid) else { continue };
            if whole.0 == 0 {
                whole = (wood(tree), leaves(tree));
                before = foliage(&sim);
            }
            if tree.tilt() < 0.9 && struck.is_none() {
                assert!(wood(tree) as f32 > 0.85 * whole.0 as f32, "{kind:?}: {} of {} cells of wood at tick {k}, it has not struck", wood(tree), whole.0);
            } else if struck.is_none() {
                struck = Some(k);
            }
            flew = flew.max(sim.leaves.air().len());
            if struck == Some(k - 30) {
                let still = sim.bodies.iter().map(leaves).sum::<u64>();
                assert!(still as f32 > 0.6 * whole.1 as f32, "{kind:?}: {still} of {} leaves are left half a second after", whole.1);
            }
        }
        let limbs = sim.bodies.len() as u64 + sim.counters.crumbled_parts - 1;
        let lie = foliage(&sim) - before;
        let lost = whole.1 - sim.bodies.iter().map(leaves).sum::<u64>();
        eprintln!("{kind:?}: struck at {struck:?}, {limbs} limbs and twigs broke off, {flew} leaves in the air at once, {lie} of the {lost} cells lost lie; slowest tick {worst:.1} ms");
        assert!(struck.is_some() && limbs >= 3, "{kind:?}: {limbs} limbs broke");
        // (of every tree its own share: a birch has a tenth of a lime's leaves)
        assert!(flew > 1500 && lie * 12 > lost, "{kind:?}: {flew} leaves in the air, {lie} of the {lost} cells lost lie");
    }

    /// The limbs and sprigs that break off lie where they fell, though their
    /// leaves wilt for minutes, and the solver is done with them. (Sprigs that
    /// stood on their bit of wood alone sank into the ground over and over, and
    /// nothing with a leaf on it counted as lying.)
    #[test]
    fn what_breaks_off_a_tree_comes_to_rest() {
        let mut sim = cut_down(crate::flora::Grown::Cherry, 3);
        let mut awake = 0;
        for k in 0..900 {
            sim.step();
            if k >= 600 {
                awake += sim.bodies.iter().filter(|b| !b.sleeping && b.bedded.is_none()).count();
            }
        }
        assert!(sim.bodies.len() > 4, "nothing broke off it");
        assert!(sim.bodies.iter().any(|b| b.fall.is_some()), "its leaves are down already");
        assert_eq!(sim.counters.bodies_surfaced, 0, "something sank into the ground");
        let share = awake as f32 / (300 * sim.bodies.len()) as f32;
        assert!(share < 0.25, "{share} of it never came to rest");
    }

    #[test]
    fn twigs_rot_away_and_planks_do_not() {
        let mut w = World::with_chunks(dm(2, 1, 2));
        w.fill_box(IVec3::ZERO, dm(64, 4, 64), DIRT);
        let mut sim = Sim::new(w);
        let stick = |x: i32, m: MaterialId| block(dm(1, 1, 6), m).iter().map(|c| (c.0 + dm(x, 5, 20), m)).collect::<Vec<_>>();
        sim.spawn_body(VoxelBody::from_world_cells(0, &stick(20, LOG)));
        let keep = sim.spawn_body(VoxelBody::from_world_cells(0, &stick(40, PLANKS)));
        for _ in 0..ROT_TICKS / 2 {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 2, "it lies there for a while");
        for _ in 0..ROT_TICKS {
            sim.step();
        }
        assert_eq!(sim.bodies.iter().map(|b| b.id).collect::<Vec<_>>(), [keep]);
    }
}
