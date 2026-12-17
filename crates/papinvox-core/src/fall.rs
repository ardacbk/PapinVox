//! What becomes of a tree that came loose: it tips over away from the blow,
//! clears the crowns around it, loses its leaves once it lies, and the twigs
//! it leaves behind rot away.
//!
//! All of it is simulation state driven by the fixed tick: a felling plays
//! out the same in a replay and after a save.

use crate::body::{cell_m, VoxelBody};
use crate::material::ids::{BEAM_X, BEAM_Z, PLANKS, POST};
use crate::material::is_foliage;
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
}

/// Wood as it grows, not worked into posts and planks.
pub fn grown(m: MaterialId) -> bool {
    is_foliage(m) || (crate::field::timber(m) && !matches!(m, PLANKS | POST | BEAM_X | BEAM_Z))
}

/// Ticks after which a fall that got nowhere is over.
const GIVE_UP: u64 = 12 * TICK_HZ as u64;
/// Ticks it takes the crown of a tree on the ground to lose its leaves.
const SHED_TICKS: u64 = 5 * TICK_HZ as u64 / 2;
/// Largest piece of grown wood that rots away, in m³ (a branch as thick as
/// an arm and two metres long), and the ticks it has to lie still for it.
const TWIG_M3: f32 = 0.03;
const ROT_TICKS: u32 = 25 * TICK_HZ;

impl Fall {
    /// Is it still on its way down?
    pub fn falling(&self) -> bool {
        self.down == 0
    }

    /// The way to go: along `wish` (the blow, or the way the tree leans),
    /// turned aside where another trunk stands in that way.
    pub fn choose(world: &World, foot: Vec3, height: f32, wish: Vec3) -> Vec3 {
        let m = 1.0 / cell_m();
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

    /// Take out the leaves of the bricks whose turn comes between `from` and
    /// `to` thousandths. Every brick has its own turn, so the crown thins
    /// out all over. Returns the (middle, leaf, cells) of each brick, local.
    pub(crate) fn shed(&mut self, from: u16, to: u16) -> Vec<(Vec3, MaterialId, u32)> {
        let nb = (self.dims + IVec3::splat(BRICK - 1)) / BRICK;
        let mut out = vec![];
        let mut bricks = vec![];
        let mut gone: Vec<(IVec3, MaterialId)> = vec![];
        for z in 0..nb.z {
            for y in 0..nb.y {
                for x in 0..nb.x {
                    let b = IVec3::new(x, y, z);
                    let turn = (crate::rng::hash2(crate::rng::hash2(self.id as u32, x, y), z, 0x1eaf) >> 8) % 1000;
                    if turn < from as u32 || turn >= to as u32 {
                        continue;
                    }
                    let o = b * BRICK;
                    let Some(cells) = self.cells.brick(o) else { continue };
                    let at = gone.len();
                    for (i, &m) in cells.iter().enumerate() {
                        if m != AIR && is_foliage(m) {
                            let i = i as i32;
                            gone.push((o + IVec3::new(i & 7, (i >> 3) & 7, i >> 6), m));
                        }
                    }
                    let n = gone.len() - at;
                    if n > 0 {
                        out.push((o.as_vec3() + Vec3::splat(BRICK as f32 * 0.5), gone[at + n / 2].1, n as u32));
                        bricks.push(b);
                    }
                }
            }
        }
        // a tuft without any wood stays what it is
        if gone.is_empty() || gone.len() >= self.solid {
            return vec![];
        }
        self.drop_cells(&gone, bricks);
        out
    }

    /// Does this piece rot away when left lying: small, and grown wood only?
    pub(crate) fn rots(&self) -> bool {
        self.solid as f32 * cell_m().powi(3) <= TWIG_M3 && self.solid_cells().all(|(_, m)| grown(m))
    }
}

/// How much of its leaves a tree has lost, in thousandths: a few on the way
/// down, the rest once it lies, fewer and fewer towards the end.
pub(crate) fn shed_at(f: &Fall, tick: u64) -> u16 {
    if f.falling() {
        return ((tick - f.since) / 2).min(120) as u16;
    }
    let t = ((tick - f.down) as f32 / SHED_TICKS as f32).min(1.0);
    let gone = 1.0 - (1.0 - t) * (1.0 - t);
    (f.shed as f32).max(120.0 + 880.0 * gone).ceil() as u16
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
    let still = b.sleeping || (b.linvel.length() < 0.35 && b.angvel.length() < 0.8);
    b.still = if still { (b.still + 1).min(1 << 30) } else { 0 };
    // the cells are looked at when the time is up, and now and then after
    b.still >= ROT_TICKS && b.still.is_multiple_of(ROT_TICKS) && b.rots()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{DIRT, LEAVES, LOG};
    use crate::sim::{Command, Sim};

    /// A trunk of 4 x 4 cells and 40 high with a crown, next to another one
    /// whose crown grows into it (cells of 10 cm: 4 m high).
    fn grove() -> World {
        let mut w = World::with_chunks(IVec3::new(4, 3, 4));
        w.fill_box(IVec3::ZERO, IVec3::new(128, 8, 128), DIRT);
        for x in [60, 70] {
            w.fill_box(IVec3::new(x - 6, 38, 54), IVec3::new(x + 10, 50, 70), LEAVES);
            w.fill_box(IVec3::new(x, 8, 60), IVec3::new(x + 4, 48, 64), LOG);
        }
        // a limb of the first grown against the trunk of the second
        w.fill_box(IVec3::new(64, 36, 61), IVec3::new(70, 37, 62), LOG);
        w
    }

    fn fell(sim: &mut Sim, dir: IVec3) {
        for id in 1..40 {
            let mut line = (0..6).flat_map(|z| (50..64).map(move |x| IVec3::new(x, 14, 59 + z)));
            let at = line.find(|&p| crate::field::timber(sim.world.material(p)));
            let Some(at) = at else { break };
            sim.submit(Command::Stroke { op_id: id, at, radius: 3, mode: crate::field::Stroke::Hew { dir, edge: IVec3::ZERO } });
            sim.step();
            if sim.breaks.contains(&id) {
                return;
            }
        }
        panic!("the trunk never gave way");
    }

    #[test]
    fn a_felled_tree_lies_down_bare_next_to_another() {
        let mut sim = Sim::new(grove());
        let leaves = sim.world.material_counts()[&LEAVES];
        fell(&mut sim, IVec3::new(64, 0, 0));
        for _ in 0..40 {
            sim.step();
        }
        let tree = sim.bodies.iter().max_by_key(|b| b.solid).expect("it came loose");
        assert!(tree.solid > 500 && tree.fall.is_some());
        let id = tree.id;
        for _ in 0..900 {
            sim.step();
        }
        let tree = sim.bodies.iter().find(|b| b.id == id).expect("the log stays");
        assert!(tree.tilt().to_degrees() > 60.0, "tilted {:.0} degrees", tree.tilt().to_degrees());
        assert!(tree.solid_cells().all(|(_, m)| !is_foliage(m)), "the leaves are gone");
        assert!(tree.sleeping, "and it lies still");
        assert!(sim.world.material(IVec3::new(71, 30, 62)) == LOG, "the other tree stands");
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
        for id in 1..40 {
            let at = (0..6).flat_map(|z| (50..64).map(move |x| IVec3::new(x, 14, 59 + z))).find(|&p| crate::field::timber(sim.world.material(p)));
            let Some(at) = at else { break };
            sim.submit(Command::Stroke { op_id: id, at, radius: 3, mode: crate::field::Stroke::Hew { dir: IVec3::new(64, 0, 0), edge: IVec3::ZERO } });
            sim.step();
            tally(&sim, &mut wood);
            if sim.breaks.contains(&id) {
                break;
            }
        }
        let notch = wood;
        assert!(notch > 0);
        for _ in 0..40 {
            sim.step();
            tally(&sim, &mut wood);
        }
        let tree = sim.bodies.iter().max_by_key(|b| b.solid).expect("it came loose");
        let logs = tree.solid_cells().filter(|c| !is_foliage(c.1)).count() as i64;
        assert!(logs > 500);
        assert_eq!(wood - notch, logs, "the trunk, every cell of it once");
    }

    /// Saved half way down, the tree goes on falling and shedding.
    #[test]
    fn a_fall_survives_a_save() {
        let p = crate::gen::GenParams { chunks: IVec3::new(4, 3, 4), scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut sim = Sim::new(grove());
        fell(&mut sim, IVec3::new(64, 0, 0));
        for _ in 0..70 {
            sim.step();
        }
        let before = sim.bodies.iter().find_map(|b| b.fall).expect("on its way");
        let (mut back, _) = crate::save::read_checkpoint(&crate::save::write_checkpoint(&sim, &p)).unwrap();
        assert_eq!(back.bodies.iter().find_map(|b| b.fall), Some(before));
        for _ in 0..700 {
            back.step();
        }
        assert!(back.bodies.iter().all(|b| b.fall.is_none() && b.solid_cells().all(|(_, m)| !is_foliage(m))));
    }

    /// A world saved before goes on under the new rules: the trees that lay
    /// there lose their leaves too.
    #[test]
    fn trees_felled_before_shed_once_the_rules_change() {
        let mut sim = Sim::new(grove());
        sim.support_rev = 5;
        let cells: Vec<_> = (0..30).flat_map(|x| (0..3).map(move |z| (IVec3::new(20 + x, 9, 20 + z), if x < 20 { LOG } else { LEAVES }))).collect();
        let mut b = VoxelBody::from_world_cells(0, &cells);
        b.rot = glam::Quat::from_rotation_z(1.4);
        sim.spawn_body(b);
        sim.submit(Command::Rules { rev: crate::sim::SUPPORT_REV });
        for _ in 0..400 {
            sim.step();
        }
        assert_eq!(sim.support_rev, crate::sim::SUPPORT_REV);
        assert!(sim.bodies[0].solid_cells().all(|(_, m)| m == LOG));
    }

    #[test]
    fn twigs_rot_away_and_planks_do_not() {
        let mut w = World::with_chunks(IVec3::new(2, 1, 2));
        w.fill_box(IVec3::ZERO, IVec3::new(64, 4, 64), DIRT);
        let mut sim = Sim::new(w);
        let stick = |x: i32, m: MaterialId| (0..6).map(|i| (IVec3::new(x, 5, 20 + i), m)).collect::<Vec<_>>();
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
