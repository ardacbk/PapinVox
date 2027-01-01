//! Joints between loose bodies, and between a body and a fixed point.
//!
//! A [`Joint`] ties two [`End`]s together: a rope (no further apart than
//! its length), a ball joint (the two points stay together, free to turn),
//! a hinge (they turn about one axis only), a weld, a spring or a slider
//! with stops. A [`Drive`] can power, brake or suspend a joint. An end is a
//! point in the world or of a body, held by the material it was tied to: it
//! goes with the piece that has that material when a body is cut in two or a
//! wall comes down, and lets go when the material is destroyed. A joint
//! snaps when it has to carry more than its strength. Joints are made and cut by commands
//! ([`crate::sim::Command::Join`], [`crate::sim::Command::Unjoin`]), so a
//! replay ties the same knots, and they are part of a save.

use crate::body::VoxelBody;
use crate::world::{Voxel, World};
use glam::{IVec3, Quat, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum JointKind {
    /// The ends are never further apart than the joint's length.
    Rope = 0,
    /// The ends stay at one point; the bodies turn freely about it.
    Ball = 1,
    /// As [`JointKind::Ball`], turning about the joint's axis only.
    Hinge = 2,
    /// The bodies keep the pose they had to each other.
    Weld = 3,
    /// The bodies slide along an axis, with a stop at either end.
    /// Length is the distance from the neutral position to each stop.
    Slider = 4,
    /// An axial spring between the two picked points, free to swing.
    /// Length is the distance between the ends at rest.
    Spring = 5,
}

impl JointKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        [Self::Rope, Self::Ball, Self::Hinge, Self::Weld, Self::Slider, Self::Spring].get(v as usize).copied()
    }
}

/// Actuation in SI units, independent of the voxel size.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Drive {
    /// No motor or spring. A slider still has its two stops.
    #[default]
    Free,
    /// Stiffness in N/m and damping in N s/m; on a hinge N m a radian and
    /// N m s a radian. A slider or a hinge centres on its initial position;
    /// with no stiffness it only slows down, as with a generator's load. A
    /// spring spans the rest length set when joined.
    Elastic { stiffness: f32, damping: f32 },
    /// Target speed of the second end relative to the first (rad/s on
    /// a hinge, m/s on a slider) and maximum torque (N m) or force (N).
    /// Zero speed brakes the shaft or slide.
    Motor { speed: f32, limit: f32 },
}

impl Drive {
    pub(crate) fn valid(self, kind: JointKind) -> bool {
        match self {
            Self::Free => kind != JointKind::Spring,
            Self::Elastic { stiffness, damping } => {
                let (stiff, damped) = (stiffness.is_finite() && stiffness >= 0.0, damping.is_finite() && damping >= 0.0);
                // (a slider or a hinge can do with damping alone: a brake, a generator)
                stiff
                    && damped
                    && (stiffness > 0.0 || kind != JointKind::Spring && damping > 0.0)
                    && !matches!(kind, JointKind::Rope | JointKind::Ball | JointKind::Weld)
            }
            Self::Motor { speed, limit } => matches!(kind, JointKind::Slider | JointKind::Hinge) && speed.is_finite() && limit.is_finite() && limit > 0.0,
        }
    }
}

/// One end of a joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    /// A fixed point, global cells.
    World(Vec3),
    /// A point of body `id`, in the body's pattern frame (local cells plus
    /// [`VoxelBody::pattern`]): the same after the body is cut or cropped.
    Body { id: u64, at: Vec3 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joint {
    pub id: u64,
    pub kind: JointKind,
    pub ends: [End; 2],
    /// The material each end is tied to: a point in the same frame as the
    /// end. None for an end fixed in the open air.
    pub grips: [Option<Vec3>; 2],
    /// What turns a direction of the world as it was when the joint was
    /// made into each end's frame (a weld's pose, a hinge's axis).
    pub frames: [Quat; 2],
    /// A rope or spring's length or a slider's half travel, cells.
    pub length: f32,
    /// A hinge or slider axis, in the world as it was when the joint was made.
    pub axis: Vec3,
    /// Motor or elastic response in the joint's free direction.
    pub drive: Drive,
    /// Running mean of the reaction force in newtons,
    /// kept even when the joint has no breaking load.
    pub load: f32,
    /// The force it carries before it snaps, N; 0 for any.
    pub strength: f32,
    /// Where the ends are now, global cells (for drawing; kept up by the
    /// simulation).
    pub at: [Vec3; 2],
}

/// What becomes of an end that is tied to material.
pub(crate) enum Tied {
    Still,
    /// It is tied to this now, that by this, and turns what directions it has
    /// like so.
    To(End, Vec3, Quat),
    /// The material is gone.
    Lost,
}

/// An `end` goes with the piece that has the material at `grip`, out of the
/// land or off a body that was cut. It was `last` at that place. The land is
/// looked at when it `changed`.
pub(crate) fn tied(end: End, grip: Vec3, last: Vec3, world: &World, bodies: &[VoxelBody], changed: bool) -> Tied {
    match end {
        End::World(at) if changed && !world.holds(grip) => match bodies.iter().find(|b| b.holds(b.to_pattern(grip))) {
            Some(b) => Tied::To(End::Body { id: b.id, at: b.to_pattern(at) }, b.to_pattern(grip), b.rot.inverse()),
            None => Tied::Lost,
        },
        End::World(_) => Tied::Still,
        End::Body { id, .. } if bodies.binary_search_by_key(&id, |b| b.id).is_ok_and(|i| bodies[i].holds(grip)) => Tied::Still,
        // the part that has the material, where the end last was
        End::Body { at, .. } => match bodies.iter().find(|b| b.holds(grip) && b.from_pattern(at).distance_squared(last) <= 9.0) {
            Some(b) => Tied::To(End::Body { id: b.id, at }, grip, Quat::IDENTITY),
            None => Tied::Lost,
        },
    }
}

/// Ball joints transmit resistance to a fixed support. Free assemblies
/// have no support to transfer their linear momentum to.
pub(crate) fn suspended(joints: &[Joint]) -> std::collections::BTreeSet<u64> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut edges: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut stack = Vec::new();
    let mut fixed = BTreeSet::new();
    for j in joints.iter().filter(|j| j.kind == JointKind::Ball) {
        match j.ends {
            [End::Body { id: a, .. }, End::Body { id: b, .. }] => {
                edges.entry(a).or_default().push(b);
                edges.entry(b).or_default().push(a);
            }
            [End::Body { id, .. }, _] | [_, End::Body { id, .. }] => stack.push(id),
            _ => {}
        }
    }
    while let Some(id) = stack.pop() {
        if fixed.insert(id) {
            if let Some(next) = edges.get(&id) {
                stack.extend(next);
            }
        }
    }
    fixed
}

impl VoxelBody {
    /// The world point `p` (cells) in this body's pattern frame.
    pub fn to_pattern(&self, p: Vec3) -> Vec3 {
        self.to_local(p) + self.pattern.as_vec3()
    }

    /// The pattern-frame point `at` in the world (cells).
    pub fn from_pattern(&self, at: Vec3) -> Vec3 {
        self.to_world(at - self.pattern.as_vec3())
    }

    /// Is the world point `p` (cells) in this body's material, or on its
    /// surface (within a third of a cell)?
    pub fn touches(&self, p: Vec3) -> bool {
        let l = self.to_local(p);
        [Vec3::ZERO, Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z]
            .into_iter()
            .any(|d| crate::material::blocks_ray(self.get((l + d * 0.34).floor().as_ivec3())))
    }

    /// Is there material within a cell of the pattern-frame point `at`?
    pub fn holds(&self, at: Vec3) -> bool {
        holds(|c| crate::material::blocks_ray(self.get(c)), at - self.pattern.as_vec3())
    }
}

/// Is a cell for which `solid` holds within a cell of `at`?
fn holds(solid: impl Fn(IVec3) -> bool, at: Vec3) -> bool {
    let c = at.floor().as_ivec3();
    (0..27).any(|i| solid(c + IVec3::new(i % 3, i / 3 % 3, i / 9) - 1))
}

impl World {
    /// Is there land to tie to within a cell of `at`? Land that is not
    /// loaded holds what was tied to it.
    pub(crate) fn holds(&self, at: Vec3) -> bool {
        holds(|c| matches!(self.get(c), Voxel::Unloaded) || crate::material::blocks_ray(self.material(c)), at)
    }
}

impl Joint {
    /// Where end `k` is, given the bodies sorted by id; `None` when its
    /// body is gone.
    pub fn end_world(&self, k: usize, bodies: &[VoxelBody]) -> Option<Vec3> {
        match self.ends[k] {
            End::World(p) => Some(p),
            End::Body { id, at } => bodies.binary_search_by_key(&id, |b| b.id).ok().map(|i| bodies[i].from_pattern(at)),
        }
    }

    pub fn digest(&self) -> u64 {
        let mut h = self.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (self.kind as u64) << 56;
        let mut mix = |v: f32| h = h.rotate_left(9) ^ u64::from(v.to_bits()).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        for e in &self.ends {
            match *e {
                End::World(p) => p.to_array().into_iter().for_each(&mut mix),
                End::Body { id, at } => {
                    mix(id as f32);
                    at.to_array().into_iter().for_each(&mut mix);
                }
            }
        }
        mix(self.length);
        mix(self.strength);
        match self.drive {
            Drive::Free => {}
            Drive::Motor { speed, limit } => {
                mix(1.0);
                mix(speed);
                mix(limit);
            }
            Drive::Elastic { stiffness, damping } => {
                mix(2.0);
                mix(stiffness);
                mix(damping);
            }
        }
        if self.load != 0.0 {
            mix(self.load);
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::*;
    use crate::scene::{self, dm, dmf};
    use crate::sim::{Command, Sim, TimedCommand};
    use crate::world::{EditShape, MaterialId};
    use crate::RES;

    fn floor() -> World {
        let mut w = World::with_chunks(dm(3, 3, 2));
        w.apply_edit(1, EditShape::Box { min: IVec3::ZERO, max: dm(96, 4, 64) }, STONE);
        w
    }

    fn block(m: MaterialId, at: IVec3, size: IVec3) -> VoxelBody {
        let cells: Vec<_> = scene::block(size, m).iter().map(|c| (at + c.0, m)).collect();
        VoxelBody::from_world_cells(0, &cells)
    }

    /// Decimetres of a point.
    fn in_dm(p: Vec3) -> Vec3 {
        p / RES as f32
    }

    fn join(kind: JointKind, a: Vec3, b: Vec3, strength: f32) -> Command {
        Command::Join { kind: kind as u8, a, b, length: 0.0, axis: Vec3::Z, strength }
    }

    /// A stone ball of 40 cm on 2 m of rope, let go from the side.
    fn pendulum(strength: f32) -> Sim {
        let mut sim = Sim::new(floor());
        sim.spawn_body(block(STONE, dm(60, 48, 30), dm(4, 4, 4)));
        sim.submit(join(JointKind::Rope, dmf(40.0, 50.0, 32.0), dmf(60.5, 50.0, 32.0), strength));
        sim.step();
        sim
    }

    #[test]
    fn a_weight_on_a_rope_swings_under_its_hook_and_never_gets_further_away() {
        let mut sim = pendulum(0.0);
        assert_eq!(sim.joints.len(), 1);
        assert!(matches!(sim.joints[0].ends, [End::World(_), End::Body { id: 1, .. }]), "{:?}", sim.joints[0].ends);
        let hook = Vec3::new(40.0, 50.0, 32.0);
        let (mut lowest, mut far_side) = (f32::MAX, f32::MAX);
        for _ in 0..240 {
            sim.step();
            let at = in_dm(sim.joints[0].at[1]);
            assert!(at.distance(hook) < 20.5 * 1.03, "the rope holds: {}", at.distance(hook));
            lowest = lowest.min(at.y);
            far_side = far_side.min(at.x);
        }
        assert!(lowest < 31.5, "it swung down through the bottom: {lowest}");
        assert!(far_side < 28.0, "and up the other side: {far_side}");
        assert_eq!(sim.bodies.len(), 1);
        assert!(sim.snapped.is_empty());
    }

    /// What hangs still loads its rope with its weight: a rope a third
    /// stronger than that holds it, one a third weaker does not, alone and
    /// as the last of a row of weights on ropes.
    #[test]
    fn a_hanging_weight_loads_its_rope_with_its_weight() {
        for row in [1usize, 4] {
            for (factor, holds) in [(1.3, true), (0.7, false)] {
                let mut sim = Sim::new(floor());
                let mut weight = 0.0;
                for k in 0..row {
                    let y = 52 - 8 * k as i32;
                    sim.spawn_body(block(STONE, dm(60, y - 6, 30), dm(4, 4, 4)));
                    weight = sim.bodies[0].mass.mass_kg * crate::physics::GRAVITY_MS2;
                    // the top one carries them all
                    let strength = if k == 0 { weight * row as f32 * factor } else { 0.0 };
                    sim.submit(join(JointKind::Rope, dmf(62.0, y as f32 + 2.5, 32.0), dmf(62.0, y as f32 - 2.5, 32.0), strength));
                }
                let mut snapped = false;
                for t in 0..240 {
                    sim.step();
                    assert!(t > 0 || sim.joints.iter().filter(|j| matches!(j.ends, [End::Body { .. }, End::Body { .. }])).count() == row - 1, "tied in a row");
                    snapped |= !sim.snapped.is_empty();
                }
                assert_eq!(!snapped, holds, "{row} weights of {weight} N on a rope of {factor} times that");
            }
        }
    }

    #[test]
    fn a_rope_too_weak_for_its_load_snaps_and_one_cut_by_command_lets_go() {
        // 166 kg at the bottom of a swing of 2 m pulls with three times its weight
        let mut sim = pendulum(2500.0);
        let mut snapped_at = None;
        for t in 0..240 {
            sim.step();
            if !sim.snapped.is_empty() {
                snapped_at.get_or_insert(t);
            }
        }
        assert!(snapped_at.is_some_and(|t| t > 10), "it snapped on the way down: {snapped_at:?}");
        assert!(sim.joints.is_empty());
        assert!(in_dm(sim.bodies[0].com_world()).y < 9.0, "and the weight is on the ground");
        // the same rope, strong enough, cut by hand
        let mut sim = pendulum(40_000.0);
        for _ in 0..30 {
            sim.step();
        }
        assert_eq!(sim.joints.len(), 1);
        sim.submit(Command::Unjoin { joint: sim.joints[0].id });
        for _ in 0..200 {
            sim.step();
        }
        assert!(sim.joints.is_empty() && sim.snapped.is_empty());
        assert!(in_dm(sim.bodies[0].com_world()).y < 9.0);
    }

    #[test]
    fn a_joint_goes_with_the_part_that_has_its_cell_and_lets_go_when_the_cell_is_gone() {
        let mut sim = Sim::new(floor());
        // a bar of 12 cells hanging by its right end from a ball joint
        sim.spawn_body(block(PLANKS, dm(30, 40, 30), dm(12, 1, 1)));
        sim.submit(join(JointKind::Ball, dmf(41.5, 41.5, 30.5), dmf(41.5, 40.5, 30.5), 0.0));
        for _ in 0..5 {
            sim.step();
        }
        assert_eq!(sim.joints.len(), 1);
        // cut it in the middle: the right part stays on the joint, the left one falls
        let cut = sim.bodies[0].to_world(dmf(5.5, 0.5, 0.5)).floor().as_ivec3();
        sim.submit(Command::Edit { op_id: 9, shape: EditShape::Sphere { center: cut, radius: RES as f32 }, material: AIR });
        for _ in 0..180 {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 2);
        assert_eq!(sim.joints.len(), 1, "{:?}", sim.snapped);
        let End::Body { id, .. } = sim.joints[0].ends[1] else { panic!("{:?}", sim.joints[0]) };
        let (held, fallen) = if sim.bodies[0].id == id { (&sim.bodies[0], &sim.bodies[1]) } else { (&sim.bodies[1], &sim.bodies[0]) };
        assert!(in_dm(held.com_world()).y > 30.0 && in_dm(fallen.com_world()).y < 7.0, "{} {}", held.com_world(), fallen.com_world());
        assert!(sim.joints[0].at[1].distance(dmf(41.5, 41.5, 30.5)) < 1.5 * RES as f32, "{:?}", sim.joints[0].at);
        // dig the joint's own cell and its neighbours away
        let at = sim.joints[0].at[1];
        sim.submit(Command::Edit { op_id: 10, shape: EditShape::Sphere { center: at.floor().as_ivec3(), radius: 2.0 * RES as f32 }, material: AIR });
        let mut let_go = false;
        for _ in 0..180 {
            sim.step();
            let_go |= !sim.snapped.is_empty();
        }
        assert!(let_go && sim.joints.is_empty());
        assert!(sim.bodies.iter().all(|b| in_dm(b.com_world()).y < 7.0));
    }

    #[test]
    fn a_hinged_door_swings_about_its_axis_and_a_welded_one_does_not_move() {
        let door = |kind: JointKind| {
            let mut sim = Sim::new(floor());
            // a post in the ground and a door of 1 x 2 m a cell from it
            sim.world.apply_edit(2, EditShape::Box { min: dm(30, 4, 30), max: dm(31, 30, 31) }, STONE);
            sim.spawn_body(block(PLANKS, dm(32, 6, 30), dm(10, 20, 1)));
            for y in [8.0, 24.0] {
                sim.submit(Command::Join { kind: kind as u8, a: dmf(30.5, y, 30.5), b: dmf(32.5, y, 30.5), length: 0.0, axis: Vec3::Y, strength: 0.0 });
            }
            sim.step();
            assert_eq!(sim.joints.len(), 2);
            for _ in 0..40 {
                let at = sim.bodies[0].to_world(dmf(9.5, 10.0, 0.5));
                sim.submit(Command::Push { body: 1, at, dir: Vec3::Z, speed: 2.0 });
                sim.step();
            }
            for _ in 0..30 {
                sim.step();
            }
            let b = &sim.bodies[0];
            (in_dm(b.to_world(dmf(9.5, 10.0, 0.5))), in_dm(b.to_world(dmf(0.5, 10.0, 0.5))))
        };
        let (free, hinge) = door(JointKind::Hinge);
        assert!((free.z - 30.5).abs() > 3.0, "the free edge swung out: {free}");
        assert!((hinge.distance(Vec3::new(31.5, 16.0, 30.5)) - 1.0).abs() < 0.3 && (free.y - 16.0).abs() < 0.6, "about the post, upright: {hinge} {free}");
        let (free, hinge) = door(JointKind::Weld);
        assert!(free.distance(Vec3::new(41.5, 16.0, 30.5)) < 1.0 && hinge.distance(Vec3::new(32.5, 16.0, 30.5)) < 0.6, "{free} {hinge}");
    }

    /// What hangs from a beam falls when the beam goes: with it when the
    /// beam comes loose, on its own when the wood it is tied to is dug away.
    #[test]
    fn a_rope_goes_with_the_beam_it_is_tied_to() {
        for cut_loose in [true, false] {
            let mut sim = Sim::new(floor());
            sim.world.apply_edit(2, EditShape::Box { min: dm(20, 4, 30), max: dm(22, 40, 32) }, LOG);
            sim.world.apply_edit(3, EditShape::Box { min: dm(22, 38, 30), max: dm(50, 40, 32) }, LOG);
            sim.spawn_body(block(STONE, dm(44, 20, 30), dm(3, 3, 3)));
            sim.submit(join(JointKind::Rope, dmf(45.5, 38.0, 31.0), dmf(45.5, 23.0, 31.0), 0.0));
            for _ in 0..30 {
                sim.step();
            }
            assert!(in_dm(sim.bodies[0].com_world()).y > 20.0, "it hangs");
            let gone = if cut_loose { (dm(20, 10, 30), dm(22, 14, 32)) } else { (dm(43, 38, 30), dm(48, 40, 32)) };
            sim.submit(Command::Edit { op_id: 9, shape: EditShape::Box { min: gone.0, max: gone.1 }, material: AIR });
            for _ in 0..180 {
                sim.step();
            }
            let stone = sim.bodies.iter().find(|b| b.id == 1).unwrap();
            assert!(in_dm(stone.com_world()).y < 12.0, "cut loose {cut_loose}: {}", stone.com_world());
            assert_eq!(sim.joints.len(), usize::from(cut_loose));
            assert!(sim.joints.iter().all(|j| matches!(j.ends, [End::Body { .. }, End::Body { .. }])), "tied to the fallen beam");
        }
    }

    #[test]
    fn joints_come_back_from_a_replay_and_from_a_save() {
        let cmds = vec![
            TimedCommand {
                tick: 3,
                seq: 0,
                cmd: Command::Join {
                    kind: 2,
                    a: Vec3::new(1.5, 2.0, -3.25),
                    b: Vec3::new(4.0, 5.5, 6.0),
                    length: 7.5,
                    axis: Vec3::new(0.0, 1.0, 0.0),
                    strength: 1200.0,
                },
            },
            TimedCommand { tick: 9, seq: 1, cmd: Command::Unjoin { joint: 4 } },
        ];
        let text = crate::replay::write_replay(&cmds);
        assert_eq!(crate::replay::parse_replay(&text).unwrap(), cmds);
        // a save in the middle of a swing goes on as the run it was taken from
        let p = crate::gen::GenParams { chunks: dm(2, 4, 2), trees: false, ..Default::default() };
        let mut a = Sim::new(crate::gen::generate_world(&p));
        let top = p.chunks.y * 32 / RES - 8;
        a.spawn_body(block(STONE, dm(40, top - 4, 30), dm(3, 3, 3)));
        a.submit(join(JointKind::Rope, dmf(30.0, top as f32, 31.5), dmf(40.5, top as f32 - 2.5, 31.5), 0.0));
        for _ in 0..20 {
            a.step();
        }
        assert_eq!(a.joints.len(), 1);
        let (mut b, _) = crate::save::read_checkpoint(&crate::save::write_checkpoint(&a, &p)).unwrap();
        assert_eq!(b.joints, a.joints);
        assert_eq!(a.digest(), b.digest());
        for _ in 0..120 {
            a.step();
            b.step();
        }
        assert_eq!(b.joints.len(), 1);
        let gap = a.bodies[0].com_world().distance(b.bodies[0].com_world());
        assert!(gap < RES as f32, "{gap} cells apart");
        assert!(in_dm(b.joints[0].at[1]).distance(Vec3::new(30.0, top as f32, 31.5)) < 11.5);
    }

    /// A grab swings the hanging ball: pulled sideways by a point for a
    /// second it leaves the vertical and the rope still holds it.
    #[test]
    fn a_pull_swings_what_hangs_on_a_rope() {
        let mut w = World::new();
        w.fill_box(dm(0, 0, 0), dm(64, 2, 64), STONE);
        w.fill_box(dm(30, 40, 30), dm(32, 42, 32), STONE);
        w.compact_all();
        let mut sim = Sim::new(w);
        let id = sim.spawn_body(VoxelBody::from_local(0, dm(3, 3, 3), &scene::block(dm(3, 3, 3), STONE), dmf(31.0, 21.5, 31.0), Quat::IDENTITY));
        sim.submit(Command::Join {
            kind: JointKind::Rope as u8,
            a: dmf(31.0, 40.5, 31.0),
            b: dmf(31.0, 21.5, 31.0),
            length: 0.0,
            axis: Vec3::Y,
            strength: 0.0,
        });
        for _ in 0..30 {
            sim.step();
        }
        let rest = sim.bodies[0].com_world();
        assert!(rest.y < 24.5 * RES as f32, "it hangs under the hook: {rest}");
        for _ in 0..60 {
            let at = sim.bodies[0].com_world();
            sim.submit(Command::Pull { body: id, at, target: at + dmf(20.0, 0.0, 0.0), force: 1500.0 });
            sim.step();
        }
        let b = &sim.bodies[0];
        let swung = b.com_world();
        assert!(swung.x - rest.x > 5.0 * RES as f32, "pulled aside: {rest} to {swung}");
        assert_eq!(sim.joints.len(), 1, "the rope holds");
        let [hook, end] = sim.joints[0].at.map(in_dm);
        assert!(hook.distance(end) < 19.0 * 1.05, "and keeps its length: {}", hook.distance(end));
    }
}
