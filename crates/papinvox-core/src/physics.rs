//! Rapier integration for detached voxel bodies.
//!
//! * Each [`VoxelBody`] becomes a dynamic Rapier body with one `Voxels` collider
//!   (0.1 m cells, same frame as the drawn volume) and explicit mass properties
//!   from [`crate::body::mass_properties`] (collider density 0).
//! * Terrain is ONE static collider of voxels in global cell keys, so there are
//!   no chunk seams to snag on. It mirrors only *exposed* solid cells (a face
//!   touches air/water) of blocks near bodies, and follows the world's change
//!   sets every tick, before the physics step (the collider is at the accepted
//!   revision whenever the solver runs). See `physics/land.rs`.
//! * Units: Rapier works in metres/seconds; the engine in cells.
//! * Colliders use 10 cm voxels, one per brick of the world ("pcells"): solid
//!   when at least half of its cells stop a body. Leaves and flowers do not:
//!   bodies brush through them, and a crown bends out of the way.
//! * Deterministic for a given binary: ordered maps on our side, Rapier with
//!   `enhanced-determinism`.

use crate::bits::{any, count, Bits};
use crate::body::VoxelBody;
use crate::fasthash::FastMap;
use crate::material::{blocks_ray, is_foliage};
use crate::world::{Brick, ChangeSet, MaterialId, World, BRICK, CELLS_PER_BRICK, CHUNK};
use crate::{RES, VOXEL_M};
use glam::{IVec3, Mat3, Vec3};
use rapier3d::parry::bounding_volume::{Aabb, BoundingVolume as _};
use rapier3d::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

mod bed;
mod cells;
mod contacts;
mod land;
mod manifolds;
mod spin;
pub(crate) use bed::Bed;
pub(crate) use contacts::{Collision, Face, Jolt, Tie, Ties};

pub const GRAVITY_MS2: f32 = 9.81;
/// How stiffly a motor keeps to its speed, 1/s: within its limit a load
/// slows it (or drags a brake along) by the acceleration the load gives,
/// divided by this.
const MOTOR_GRIP: f32 = 6000.0;
/// The impulse a blast of 1 m radius gives at its centre at most, N s: as
/// the disc it sweeps, it grows with the square of the radius.
pub const BLAST_PUSH_NS: f32 = 2500.0;

/// How hard the walking player pushes a body, N (a braced shove).
pub const PUSH_FORCE_N: f32 = 1000.0;
/// How hard the player pulls a held body towards where it holds it, N.
pub const HOLD_FORCE_N: f32 = 900.0;
/// The heaviest body the player can lift off the ground, kg.
pub const HOLD_MAX_KG: f32 = 60.0;
/// The largest impulse of a throw, N·s (up to 10 kg leave at 12 m/s, 20 kg at 6).
pub const THROW_IMPULSE_NS: f32 = 120.0;

/// Collider voxel size.
const PCELL_M: f32 = VOXEL_M * RES as f32;
/// The terrain is mirrored in blocks of `BRICK³` pcells, this many cells wide.
const BLOCK: i32 = BRICK * RES;
/// Normalized linear sleep threshold for free pieces (m/s).
pub const SLEEP_LINEAR_MS: f32 = 0.1;
/// Angular sleep threshold (rad/s) for a body without colliders.
/// With colliders the solver checks pose drift at their extent.
/// A suspended load also needs time to pass a turning point.
pub const SLEEP_ANGULAR: f32 = 0.8;
/// A body that has lain still for a while sleeps below this many times the
/// usual speeds. Its velocity is then near zero, but the solver still nudges
/// a long log resting on rough ground by up to 2-3 cm a tick, which rapier
/// counts as motion.
const SETTLED: f32 = 12.0;
/// What hangs may come to rest from a sway of so much to either side, m:
/// a fifth of a cell of the finest voxels.
const UNSEEN_SWAY_M: f32 = 0.0025;
/// Terrain within this many cells of a body's AABB is mirrored into the collider
/// (plus the distance the body can travel in two ticks).
const MARGIN_CELLS: f32 = 3.0 * RES as f32;
/// Bodies falling this far below the world are removed (cells counted as lost).
pub const KILL_Y_CELLS: f32 = -200.0;

#[derive(Default, Clone, Debug)]
pub struct PhysicsStats {
    pub bricks_mirrored: usize,
    /// Time spent mirroring new bricks this tick / worst tick (µs).
    pub last_mirror_us: u64,
    pub max_mirror_us: u64,
    pub terrain_voxels: usize,
    pub last_sync_us: u64,
    pub max_sync_us: u64,
    pub last_step_us: u64,
    pub max_step_us: u64,
    pub body_rebuilds: u64,
}

struct Handle {
    rb: RigidBodyHandle,
    revision: u64,
    /// Pcells left in the collider of one that collides as those.
    collider_cells: usize,
    /// Where the collider is, without leaves that nothing hits. Removing
    /// cells in place keeps this conservative until the next rebuild.
    bounds: Bounds,
    fill: Fill,
    feet: Feet,
    /// How many cells the body had when that was made.
    solid: usize,
    /// The blocks of the land that were last seen to around it.
    around: Span,
    /// Force of the water in the last step.
    last: WaterForce,
    /// See [`VoxelBody::rest`].
    rest: Option<WaterForce>,
    /// It was awake here at some time, so what it touches is known.
    felt: bool,
    /// Floating out of balance and touching nothing at the last query.
    unbalanced: bool,
    /// Lain still a while: it may sleep with its ends still quivering.
    settled: bool,
    /// Ticks it has not got away from where it lies, and what is ground to the
    /// solver because of it (see [`bed`]).
    lain: u32,
    bedded: Option<Bed>,
    /// Velocity, spin and centre of mass (m/s, rad/s, m) going into the
    /// last step (see [`Physics::impacts`]).
    pre: (Vec3, Vec3, Vec3),
    pre_pose: Pose,
    may_hit: bool,
    /// Collides as a few boxes and not as a grid of cells.
    boxed: bool,
    /// Earth that flows: hardly any friction (see [`Physics::slip`]).
    flow: Flow,
    /// On a joint: solved in more, shorter steps ([`JOINT_ITERATIONS`]).
    jointed: bool,
}

impl Handle {
    /// Has `b` only lost leaves that it does not stand on, or a few of those
    /// that it does?
    fn sheds(&self, b: &VoxelBody) -> bool {
        let same = self.fill.structural || b.solid as f32 > KEEPS * self.solid as f32;
        same && b.only_shed_since(self.revision) && self.feet.bear(b.mass.com)
    }
}

/// A box round a collider, and the radius of a ball round the middle of
/// that box which holds all of it: a wheel turns within its own rim, not
/// within the corners of its box. In cells of the body's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
    ball: f32,
}

impl Bounds {
    /// Round these boxes, and nothing else.
    fn of(boxes: impl Iterator<Item = Span> + Clone) -> Self {
        let (lo, hi) = boxes.clone().reduce(join).expect("a body has cells");
        let (lo, hi) = (lo.as_vec3(), (hi + IVec3::ONE).as_vec3());
        let mid = (lo + hi) * 0.5;
        let far = |b: Span| (mid - b.0.as_vec3()).abs().max((b.1 + IVec3::ONE).as_vec3() - mid).length_squared();
        Self { lo, hi, ball: boxes.map(far).fold(0.0, f32::max).sqrt() }
    }

    /// The farthest any of it is from `com`.
    fn radius(&self, com: Vec3) -> f32 {
        let corner = (self.hi - com).abs().max((self.lo - com).abs()).length();
        corner.min(self.ball + com.distance((self.lo + self.hi) * 0.5))
    }
}

/// How far ahead a moving body's contacts are looked for: one
/// step at 36 m/s.
const SOFT_CCD_M: f32 = 0.6;

/// What lies on its leaves collides as it did until it has less than this left
/// of them.
const KEEPS: f32 = 0.85;

/// What lies on the ground may have its centre of mass this far in it.
const SUNK_CELLS: f32 = 1.0;

/// The friction of loose pieces, and of earth that flows: an angle of 12
/// degrees, as debris flows have.
const FRICTION: f32 = 0.7;
const SLIPS: f32 = 0.21;
/// How soon the turning of a clod that flows is lost in the rubbing of its
/// earth, 1/s.
const KNEADS: f32 = 3.0;
/// The ball a clod flows as, to one of its volume: such balls just touch
/// where the clods they stand for fill the ground without a gap.
const GRAIN: f32 = 0.8;

/// The radius of that ball for a clod of so many cells, cells.
pub(crate) fn grain(solid: usize) -> f32 {
    (solid as f32 * 0.75 / std::f32::consts::PI).cbrt() * GRAIN
}

/// How a clod of earth goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Flow {
    /// As any other body does.
    #[default]
    No,
    /// It is shaken apart, and one grain of what flows: it slides on others
    /// and turns between them. (Clods that caught on each other with their
    /// corners stuck in a heap on any slope that is not a cliff.)
    Runs,
    /// It has come to rest in what flowed, and beds in.
    Lies,
}

/// Contacts closing slower than this (m/s, a fall of 46 cm) break nothing.
pub const IMPACT_SPEED_MS: f32 = 3.0;

/// A contact that closed fast in the last step (see [`crate::impact`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    pub body: u64,
    /// The other body; None for the terrain.
    pub other: Option<u64>,
    /// Where they met, global cells.
    pub point: Vec3,
    /// Unit normal from the other side into `body`.
    pub normal: Vec3,
    /// Closing speed along the normal going into the step, m/s.
    pub speed: f32,
    /// Energy the contact took out of the motion, J.
    pub energy: f32,
    /// Mean squared radius of the loaded contact patch in m².
    pub spread: f32,
}

/// Water density for buoyancy, kg/m³.
pub const WATER_DENSITY: f32 = 1000.0;
/// Linear water drag: force per (m/s of relative speed) per kg of displaced
/// water. 1.5 /s damps a floating plank in well under a second.
pub const WATER_DRAG: f32 = 1.5;

/// Buoyancy and drag acting on one body at the last query (debug / tests).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WaterForce {
    pub force: Vec3,
    pub torque: Vec3,
    /// Submerged volume, m³.
    pub submerged: f32,
    /// Submerged volume / body volume.
    pub fraction: f32,
    /// Centre of buoyancy, world metres (zero when dry).
    pub centre: Vec3,
}

impl WaterForce {
    /// Is this so much more or less than the force `rest` that the sleeping
    /// body `b` came to rest in that it should wake?
    ///
    /// What lies on something is held there against a turn as against a
    /// push: each counts by what it takes to move the body, 2 % of its
    /// weight for a push. (With one arm for all bodies every ripple woke a
    /// trunk of 6 m, and it crept on through the river each time.) What a
    /// joint lets turn (`jointed`) has no ground to hold it.
    fn stirs(&self, rest: &Self, b: &VoxelBody, jointed: bool) -> bool {
        const PART: f32 = 0.02;
        let (push, turn) = (self.force - rest.force, self.torque - rest.torque);
        let (mass, frame) = (b.mass.mass_kg, Mat3::from_quat(b.rot));
        let turned = turn.dot(frame * (b.mass.inertia.inverse() * (frame.transpose() * turn)));
        let much = PART * GRAVITY_MS2;
        push.length_squared() / mass + turned > much * much * mass || (jointed && turn.length() > much * mass * 0.1)
    }
}

pub struct Physics {
    pw: PhysicsWorld,
    land: land::Land,
    handles: BTreeMap<u64, Handle>,
    /// Colliders worked out ahead for bodies about to be inserted, and for
    /// which revision of them.
    ready: BTreeMap<u64, (Collider, u64)>,
    spin: spin::Spin,
    /// What the joints and contacts of the last step carried.
    reactions: contacts::Reactions,
    /// The bodies whose contacts are of interest beyond that they are hit
    /// ([`Physics::jolts`]), sorted.
    pub(crate) heed: Vec<u64>,
    /// Those that could go to pieces where they lie when the ground shakes
    /// harder than this, to their weight, sorted: they are not ground then.
    pub(crate) frail: Vec<(u64, f32)>,
    jolts: BTreeMap<u64, Jolt>,
    /// A support touching a resting body when loaded is an existing contact.
    resting: Vec<ColliderHandle>,
    mechanisms: BTreeMap<u64, Mechanism>,
    /// Forces applied for one tick, independently of the persistent water load.
    controls: Vec<(RigidBodyHandle, Vec3, Vec3)>,
    /// The fixed body the world ends of joints hold on to.
    anchor: Option<RigidBodyHandle>,
    /// Rapier's joint for each [`crate::joint::Joint`], and what it was made from.
    joints: BTreeMap<u64, (ImpulseJointHandle, [RigidBodyHandle; 2], crate::joint::Joint)>,
    /// See [`manifolds::take_care`].
    crowd: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The tick that the next step is of.
    pub(crate) clock: u64,
    pub stats: PhysicsStats,
}

impl Default for Physics {
    fn default() -> Self {
        Self::new()
    }
}

/// What a joint carried along the directions it locks and limits, N s: in
/// one of the solver's steps, whose impulse it keeps.
fn joint_impulse(ij: &ImpulseJoint) -> f32 {
    let along = |k: usize| ij.impulses[k].powi(2) + ij.data.limits[k].impulse.powi(2) + ij.data.motors[k].impulse.powi(2);
    (0..3).map(along).sum::<f32>().sqrt()
}

/// A collider of body `id` as it was when the solver took it.
struct Shell {
    id: u64,
    bounds: Aabb,
    pose: Pose,
    shape: SharedShape,
}

/// The bodies as somebody who walks among them meets them while the solver
/// has them, by id. They are where the last tick left them, as they are seen.
#[derive(Default)]
pub(crate) struct Shells(Vec<Shell>);

impl Shells {
    /// As [`Physics::bodies_near`].
    pub fn bodies_near(&self, min: Vec3, max: Vec3) -> Vec<u64> {
        let aabb = Aabb::new(min * VOXEL_M, max * VOXEL_M);
        let mut out: Vec<u64> = self.0.iter().filter(|s| s.bounds.intersects(&aabb)).map(|s| s.id).collect();
        out.dedup();
        out
    }

    /// As [`Physics::body_in_box`].
    pub fn body_in_box(&self, min: Vec3, max: Vec3) -> Option<u64> {
        let (lo, hi) = (min * VOXEL_M, max * VOXEL_M);
        let shape = rapier3d::parry::shape::Cuboid::new((hi - lo) * 0.5);
        let (pose, aabb) = (Pose::from_translation((lo + hi) * 0.5), Aabb::new(lo, hi));
        let hit = |s: &&Shell| s.bounds.intersects(&aabb) && manifolds::overlap(&pose, &shape, &s.pose, &*s.shape);
        self.0.iter().find(hit).map(|s| s.id)
    }
}

/// Derived from the joint graph only when a connection changes.
#[derive(Default)]
struct Mechanism {
    powered: bool,
    /// A pivot held by the static world, in world coordinates. The
    /// axis of a hinge between moving parts need not stay fixed.
    world_axis: Option<Vec3>,
    /// Distance along the suspension from its support, in metres.
    reach: Option<f32>,
}

impl Mechanism {
    fn collect(joints: &[crate::joint::Joint], bodies: &[VoxelBody]) -> BTreeMap<u64, Self> {
        use crate::joint::{Drive, End, JointKind};
        use std::collections::VecDeque;
        let mut map = BTreeMap::<u64, Self>::new();
        let mut neighbours = BTreeMap::<u64, Vec<(u64, f32)>>::new();
        let mut supports = VecDeque::new();
        for j in joints {
            let swinging = match j.kind {
                JointKind::Hinge | JointKind::Slider | JointKind::Spring => false,
                JointKind::Ball | JointKind::Rope => true,
                JointKind::Weld => continue,
            };
            // Use pattern-frame arms, independent of the load's current
            // pose. Rebuilding the same topology at the top of a swing
            // must not shorten its estimated period.
            let span = if swinging {
                let arms = j.ends.map(|end| match end {
                    End::Body { id, at } => bodies.binary_search_by_key(&id, |b| b.id).map_or(0., |i| {
                        let body = &bodies[i];
                        (at - body.pattern.as_vec3()).distance(body.mass.com)
                    }),
                    End::World(_) => 0.,
                });
                let cord = if j.kind == JointKind::Rope { j.length } else { 0. };
                (arms[0] + arms[1] + cord) * VOXEL_M
            } else {
                0.
            };
            for k in 0..2 {
                let End::Body { id, .. } = j.ends[k] else { continue };
                let m = map.entry(id).or_default();
                m.powered |= matches!(j.drive,Drive::Motor{speed,..} if speed!=0.);
                if j.kind == JointKind::Hinge && matches!(j.ends[1 - k], End::World(_)) {
                    m.world_axis = Some(j.axis);
                }
                if swinging {
                    match j.ends[1 - k] {
                        End::World(_) => supports.push_back((id, span)),
                        End::Body { id: other, .. } => neighbours.entry(id).or_default().push((other, span)),
                    }
                }
            }
        }
        // Follow the first path from a support to each centre of mass.
        // A loop or a second attachment need not be walked twice.
        while let Some((id, length)) = supports.pop_front() {
            let m = map.get_mut(&id).unwrap();
            if m.reach.is_some() {
                continue;
            }
            m.reach = Some(length);
            if let Some(edges) = neighbours.get(&id) {
                supports.extend(edges.iter().map(|&(to, span)| (to, length + span)));
            }
        }
        map
    }

    /// Restore the usual free-body behaviour when the last guide is cut.
    fn configure(pw: &mut PhysicsWorld, h: &mut Handle, machine: Option<&Self>) {
        let Some(rb) = pw.bodies.get_mut(h.rb) else { return };
        h.settled = false;
        // A pendulum can be almost stationary for the default sleep
        // interval on either side of a reversal. Observe at least half
        // its small-angle period: it goes through the bottom in that, at
        // its amplitude times its angular rate. It may stop once it sways
        // by less than anyone can see. (Asked to be stiller than that, the
        // links of a chain never were: the solver, passing the load from
        // one to the next, keeps them quivering by a few mm/s for good.)
        // Rapier compares half the drift.
        let default = RigidBodyActivation::default_time_until_sleep();
        let mut window = default;
        let mut velocity = pw.integration_parameters.normalized_allowed_linear_error;
        if let Some(length) = machine.and_then(|m| m.reach) {
            window = window.max(std::f32::consts::PI * (length / GRAVITY_MS2).sqrt());
            velocity = 0.5 * UNSEEN_SWAY_M * std::f32::consts::PI / window;
        }
        let (linear, angular) = match machine {
            Some(m) if m.powered => (-1., -1.),
            Some(_) => (velocity, velocity),
            None => (SLEEP_LINEAR_MS, SLEEP_ANGULAR),
        };
        let active = rb.activation_mut();
        active.time_until_sleep = window;
        active.normalized_linear_threshold = linear;
        active.angular_threshold = angular;
        for &c in rb.colliders() {
            let col = &mut pw.colliders[c];
            let mut flags = col.active_hooks();
            flags.set(ActiveHooks::MODIFY_SOLVER_CONTACTS, machine.is_some_and(|m| m.world_axis.is_some()));
            col.set_active_hooks(flags);
        }
    }
}

/// Contact constraints at the terrain. Free bodies always use the full
/// manifold. Falling crowns can brush past branches.
struct Contacts<'a> {
    world: Option<&'a World>,
    mechanisms: &'a BTreeMap<u64, Mechanism>,
    /// Collider, height of the stump (cells) and ticks since it came loose.
    trees: &'a [(ColliderHandle, f32, u64)],
}

/// Which way the ground faces round `at` (global cells), found from the land
/// itself `d` cells each way; None if a wall or an edge is there.
fn faces(world: &World, at: Vec3, d: i32) -> Option<Vec3> {
    let at = at.floor().as_ivec3();
    let top = |dx: i32, dz: i32| {
        let from = at + IVec3::new(dx, 2 * d, dz);
        let first = (0..5 * d).step_by(2).find(|&k| stops(world.material(from - IVec3::Y * k)))?;
        (first > 0).then_some((from.y - first) as f32)
    };
    let (x, z) = (top(d, 0)? - top(-d, 0)?, top(0, d)? - top(0, -d)?);
    Some(Vec3::new(-x, 2.0 * d as f32, -z).normalize())
}

/// Ticks after which a tree that still leans on a trunk slips past it.
const SLIP_TICKS: u64 = 5 * crate::sim::TICK_HZ as u64 / 2;

impl PhysicsHooks for Contacts<'_> {
    // New pairs normally wake both sides. During registration of saved
    // sleepers, neither the floor nor another sleeper is a new impact.
    // Any moving body or a support edited this tick still participates.
    fn filter_contact_pair(&self, c: &PairFilterContext) -> Option<SolverFlags> {
        let moving = |h: RigidBodyHandle| {
            let rb = &c.bodies[h];
            !rb.is_fixed() && !rb.is_sleeping()
        };
        (c.rigid_body1.is_some_and(moving) || c.rigid_body2.is_some_and(moving)).then_some(SolverFlags::default())
    }
    fn modify_solver_contacts(&self, context: &mut ContactModificationContext) {
        let body = match (context.rigid_body1, context.rigid_body2) {
            (Some(h), None) | (None, Some(h)) => h,
            _ => return,
        };
        let id = context.bodies[body].user_data as u64;
        if let Some(axis) = self.mechanisms.get(&id).and_then(|m| m.world_axis) {
            let Some(m) = context.rigid_mut() else { return };
            // The pivot already fixes translation along the axis. A
            // contact parallel to it has zero moment about that axis:
            // (r x n) . axis = 0 for every point on the face. Solving
            // this redundant row builds an arbitrary normal impulse
            // and friction locks the shaft. Side impacts still act.
            if m.normal.cross(axis).length_squared() <= f32::EPSILON {
                m.solver_contacts.clear();
                return;
            }
        }
        let (a, b) = (context.collider1, context.collider2);
        let flowing = |c: &&rapier3d::geometry::Collider| c.shape().as_ball().is_some() && c.active_hooks().contains(ActiveHooks::MODIFY_SOLVER_CONTACTS);
        let ball = |c: ColliderHandle| context.colliders.get(c).filter(flowing);
        if let Some(ball) = ball(a).or_else(|| ball(b)) {
            // the land is steps of 10 cm to the solver, which would hold a
            // round thing like a stair; earth slides on the slope they make
            let terrain_first = context.rigid_body1.is_none();
            if !terrain_first && context.rigid_body2.is_some() {
                return;
            }
            let Some(way) = self.world.and_then(|w| faces(w, ball.translation() / VOXEL_M, RES * 3 / 2)) else { return };
            let Some(m) = context.rigid_mut() else { return };
            let sign = if terrain_first { 1.0 } else { -1.0 };
            if m.normal.dot(way) * sign > 0.3 {
                *m.normal = way * sign;
            }
            return;
        }
        let Some(&(_, stump, age)) = self.trees.iter().find(|t| t.0 == a || t.0 == b) else { return };
        let Some(world) = self.world else { return };
        let terrain_first = context.rigid_body1.is_none();
        let Some(m) = context.rigid_mut() else { return };
        // a wall, not a floor
        let sideways = m.normal.y.abs() < 0.7;
        let out = if terrain_first { *m.normal } else { -*m.normal };
        // what a physics cell is made of: branches thinner than it count
        let made_of = |q: IVec3, f: &dyn Fn(MaterialId) -> bool| world.brick(q).is_some_and(|b| any(&b.bits_where(f)));
        let wood = |q: IVec3| made_of(q, &crate::field::timber);
        let mut i = 0;
        while i < m.solver_contacts.len() {
            let c = &m.solver_contacts[i];
            let p = if terrain_first { c.anchor1 } else { c.anchor2 };
            let q = (p / PCELL_M - out * 0.5).floor().as_ivec3();
            let height = p.y / PCELL_M - stump / RES as f32;
            let near = |f: &dyn Fn(IVec3) -> bool| (0..27).any(|k| f(q + IVec3::new(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1)));
            let solid = |q: IVec3| made_of(q, &|m| m != crate::world::AIR && !crate::material::is_foliage(m) && !crate::field::timber(m));
            let pass = if height.abs() <= 4.0 {
                // the splinters of the stump carry the trunk but do not hold
                // it by its own like a socket
                sideways && near(&wood)
            } else if height > 4.0 && near(&wood) && !near(&solid) {
                // a trunk goes on half a metre up and down, a branch does not
                let trunk = near(&|q| wood(q) && wood(q + IVec3::Y * 5) && wood(q - IVec3::Y * 5));
                *m.friction = 0.05;
                !trunk || age > SLIP_TICKS
            } else {
                false
            };
            if pass {
                m.solver_contacts.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }
}

fn key(c: IVec3) -> (i32, i32, i32) {
    (c.x, c.y, c.z)
}

/// Does `m` stop a body? Leaves and flowers give way.
#[inline]
fn stops(m: MaterialId) -> bool {
    blocks_ray(m) && !is_foliage(m)
}

/// Do cells that went from `old` to `new` begin or cease to stop bodies?
fn changes_solidity(old: MaterialId, new: MaterialId) -> bool {
    stops(old) != stops(new)
}

/// Is the pcell of brick `b` solid?
fn stops_half(b: &Brick) -> bool {
    match b {
        Brick::Empty => false,
        Brick::Uniform(m) => stops(*m),
        b => 2 * b.bits_where(&stops).iter().map(|w| w.count_ones() as i32).sum::<i32>() >= BRICK * BRICK * BRICK,
    }
}

/// Which pcells of the land things collide with.
pub(crate) fn land_fills(world: &World) -> impl Fn(IVec3) -> bool + '_ {
    |q| world.brick(q).is_some_and(stops_half)
}

/// The same for a body (as good as: what a few boxes stand for may fill more).
pub(crate) fn body_fills(b: &VoxelBody) -> impl Fn(IVec3) -> bool + '_ {
    let boxed = b.cells.places().take(MAX_BOX_CELLS + 1).count() <= MAX_BOX_CELLS;
    let fill = Fill { structural: false, least: if boxed { 1 } else { Fill::half_a_sheet(b.dims) } };
    move |q| (q * RES).cmpge(IVec3::ZERO).all() && (q * RES).cmplt(b.dims).all() && fill.holds(b, q)
}

/// How many cells of a body make a pcell of its collider.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fill {
    /// Leaves do not count: only wood carries a fallen tree. What is mostly
    /// leaves lies on those (see [`Feet::bear`]).
    structural: bool,
    /// So many cells make it solid.
    least: usize,
}

/// Cells from the first corner to the last, both included.
type Span = (IVec3, IVec3);

/// What a body comes to stand on, for each of the 26 ways it can lie: the
/// pcell of its collider that is the lowest then, and how low that reaches
/// (cells along [`Feet::ways`]).
#[derive(Clone, Debug)]
struct Feet([(IVec3, i32); 26]);

impl Feet {
    /// Down, as the faces, the edges and the corners of a cube have it.
    fn ways() -> impl Iterator<Item = IVec3> {
        (0..27).map(|i| IVec3::new(i % 3, i / 3 % 3, i / 9) - 1).filter(|&w| w != IVec3::ZERO)
    }

    /// Of a collider that fills these cells of its pcells.
    fn of(spans: impl Iterator<Item = (IVec3, Span)>) -> Self {
        let mut feet = [(IVec3::MIN, i32::MIN); 26];
        for (q, (lo, hi)) in spans {
            for (foot, way) in feet.iter_mut().zip(Self::ways()) {
                let low = (lo * way).max((hi + 1) * way).element_sum();
                if low > foot.1 {
                    *foot = (q, low);
                }
            }
        }
        Self(feet)
    }

    /// Of these balls, metres.
    fn of_balls(balls: &[(Vec3, f32)]) -> Self {
        let mut feet = Self([(IVec3::ZERO, i32::MIN); 26]);
        for (foot, way) in feet.0.iter_mut().zip(Self::ways().map(|w| w.as_vec3())) {
            let low = balls.iter().map(|&(at, r)| (way.dot(at) + way.length() * r) / VOXEL_M).fold(f32::MIN, f32::max);
            foot.1 = low.floor() as i32;
        }
        feet
    }

    /// Of one that fills all of these.
    fn of_whole(pcells: impl Iterator<Item = IVec3>) -> Self {
        Self::of(pcells.map(|q| (q, (q * RES, q * RES + RES - 1))))
    }

    /// Do they bear a body with its weight at `com`, whichever way it lies?
    /// If not, that sinks into the ground before anything of the body comes
    /// to stand on it.
    fn bear(&self, com: Vec3) -> bool {
        self.0.iter().zip(Self::ways()).all(|(foot, way)| foot.1 as f32 >= way.as_vec3().dot(com))
    }
}

/// The shape a body collides as.
enum Form {
    /// A simple piece: a few boxes that enclose its cells exactly or nearly
    /// (see [`simplify`]).
    Boxes(Vec<Span>),
    /// A clod of earth or snow, or a tuft of leaves. It has no edges to catch
    /// on anything with: as pcells, clods lock into each other and into a slope
    /// like gears.
    Balls(Vec<(Vec3, f32)>, Vec<IVec3>),
    /// Anything else: its pcells.
    Grid(SharedShape, Vec<IVec3>),
}

/// What gives way before it catches.
fn earthen(m: MaterialId) -> bool {
    use crate::material::ids::*;
    matches!(m, DIRT | GRASS | SAND | GRAVEL | MOSS | PATH | SNOW)
}

/// The balls that a clod of earth collides as, if `b` is one: their middles
/// and radii, metres in its own frame. `pcells`: the cells it has in each.
///
/// This is how grains are reckoned with in the mechanics of soils: a few
/// balls grown together do not roll like one, and cost a tenth of a grid of
/// cells that keeps sliding along another.
fn clod(b: &VoxelBody, pcells: &[(IVec3, Bits)]) -> Option<Vec<(Vec3, f32)>> {
    let (lo, hi) = pcells.iter().map(|p| (p.0, p.0)).reduce(join)?;
    let size = hi - lo + IVec3::ONE;
    let soft: u64 = b.material_counts().iter().filter(|(&m, _)| earthen(m)).map(|c| c.1).sum();
    let fills = pcells.len() as i32 * 10 > size.element_product() * 3;
    if pcells.len() < 8 || !fills || size.max_element() * 2 > size.min_element() * 5 || soft * 10 < b.solid as u64 * 7 {
        return None;
    }
    let of: Vec<(Vec3, f32)> = pcells.iter().map(|(q, cells)| (((*q).as_vec3() + 0.5) * RES as f32, count(cells) as f32)).collect();
    let balls = match pcells.len() {
        0..=27 => 3,
        _ => 4,
    };
    // as big as the earth it stands for, less what rubs off its corners
    let radius = |cells: f32| (cells * 0.75 / std::f32::consts::PI).cbrt() * VOXEL_M * ROUNDED;
    Some(clusters(&of, b.mass.com, balls).into_iter().map(|c| (c.mid * VOXEL_M, radius(c.weight))).collect())
}

/// What has no edges is as much smaller than what it stands for.
const ROUNDED: f32 = 0.85;

/// A part of some points: its middle, what it weighs, and how far its points
/// are from there, squared, on average.
struct Cluster {
    mid: Vec3,
    weight: f32,
    far2: f32,
}

/// Points with their weights in so many parts at most, round `com`: far from
/// each other first, then where most of the weight is (Lloyd).
fn clusters(of: &[(Vec3, f32)], com: Vec3, most: usize) -> Vec<Cluster> {
    let nearest =
        |mids: &[Vec3], p: Vec3| (0..mids.len()).min_by(|&i, &j| mids[i].distance_squared(p).total_cmp(&mids[j].distance_squared(p))).expect("there is one");
    let mut mids = vec![com];
    for k in 0..most {
        let from = |p: Vec3| mids.iter().map(|m| m.distance_squared(p)).fold(f32::MAX, f32::min);
        let next = of.iter().map(|c| c.0).max_by(|a, b| from(*a).total_cmp(&from(*b))).expect("there is one");
        if k == 0 {
            mids[0] = next;
        } else {
            mids.push(next);
        }
    }
    let mut sums = vec![];
    for _ in 0..5 {
        sums = vec![(Vec3::ZERO, 0.0, 0.0); mids.len()];
        for &(p, n) in of {
            let k = nearest(&mids, p);
            let s: &mut (Vec3, f32, f32) = &mut sums[k];
            *s = (s.0 + p * n, s.1 + n, s.2 + p.distance_squared(com) * n);
        }
        mids.iter_mut().zip(&sums).filter(|(_, s)| s.1 > 0.0).for_each(|(m, s)| *m = s.0 / s.1);
    }
    let parts = mids.into_iter().zip(sums).filter(|(_, s)| s.1 > 0.0);
    parts.map(|(mid, s)| Cluster { mid, weight: s.1, far2: (s.2 / s.1 - mid.distance_squared(com)).max(0.0) }).collect()
}

/// The balls that a tuft collides as, which lies on its leaves, like those of
/// a clod. Leaves give way before they catch, and a hundred sprigs as boxes,
/// each in among the twigs and the ground with every corner of it, took the
/// solver more than all the rest of the tree.
fn tuft(b: &VoxelBody, pcells: &[(IVec3, Bits)]) -> Vec<(Vec3, f32)> {
    // (a few hundred of its cells tell where it is)
    let all: usize = pcells.iter().map(|p| count(&p.1)).sum();
    let every = all.div_ceil(TUFT_CELLS).max(1);
    let cells = pcells.iter().flat_map(|(q, cells)| crate::bits::cells(*cells).map(move |c| (*q * RES + c).as_vec3() + 0.5));
    let of: Vec<(Vec3, f32)> = cells.step_by(every).map(|p| (p, 1.0)).collect();
    let most = (pcells.len() / 16 + TUFT_BALLS.0).min(TUFT_BALLS.1).min(of.len());
    // (a ball that is full has its cells at three fifths of its radius squared)
    let radius = |far2: f32| ((far2 * 5.0 / 3.0).sqrt() * ROUNDED).max(1.0) * VOXEL_M;
    clusters(&of, b.mass.com, most).into_iter().map(|c| (c.mid * VOXEL_M, radius(c.far2))).collect()
}

/// So many balls a tuft has, and so many of its cells are looked at, about.
const TUFT_BALLS: (usize, usize) = (4, 12);
const TUFT_CELLS: usize = 600;

/// The collider of a body, off the simulation thread for a big part.
pub(crate) struct Collider {
    form: Form,
    fill: Fill,
    feet: Feet,
}

impl Fill {
    /// Half of what a sheet as thick as this has in a pcell.
    fn half_a_sheet(dims: IVec3) -> usize {
        (dims.min(IVec3::splat(RES)).element_product() as usize).div_ceil(2)
    }

    /// The cells that count in a pcell (one of the body's bricks).
    fn cells(structural: bool, brick: &[MaterialId; CELLS_PER_BRICK]) -> Bits {
        if structural {
            crate::bits::of(brick, &|m| !is_foliage(m))
        } else {
            crate::bits::filled(brick)
        }
    }

    /// Is the pcell `q` of `b` part of its collider?
    fn holds(self, b: &VoxelBody, q: IVec3) -> bool {
        let brick = b.cells.brick(q * RES);
        brick.is_some_and(|brick| crate::bits::count(&Self::cells(self.structural, brick)) >= self.least)
    }
}

const _: () = assert!(RES == BRICK, "a body's bricks are its pcells");

impl Collider {
    pub(crate) fn new(b: &VoxelBody) -> Self {
        let inside = |structural: bool| -> Vec<(IVec3, Bits)> {
            let bricks: Vec<_> = b.cells.bricks().collect();
            let mut all = crate::crew::each(&bricks, |(q, brick)| (*q, Fill::cells(structural, brick)));
            all.retain(|(_, cells)| any(cells));
            all.sort_unstable_by_key(|(q, _)| q.to_array());
            all
        };
        let span = |(q, cells): &(IVec3, Bits)| {
            let (lo, hi) = crate::bits::span(cells);
            (q * RES + lo, q * RES + hi)
        };
        let com = b.mass.com;
        let feet_of = |pcells: &[(IVec3, Bits)]| Feet::of(pcells.iter().map(|p| (p.0, span(p))));
        let mut pcells = inside(true);
        let mut feet = feet_of(&pcells);
        let structural = feet.bear(com);
        if !structural {
            pcells = inside(false);
            let (balls, keys) = (tuft(b, &pcells), pcells.iter().map(|p| p.0).collect());
            feet = Feet::of_balls(&balls);
            if feet.bear(com) {
                return Self { form: Form::Balls(balls, keys), fill: Fill { structural, least: 1 }, feet };
            }
            feet = feet_of(&pcells);
        }
        let mut least = Fill::half_a_sheet(b.dims);
        if let Some(balls) = clod(b, &pcells) {
            return Self { form: Form::Balls(balls, pcells.iter().map(|p| p.0).collect()), fill: Fill { structural, least }, feet };
        }
        let form = simplify(pcells.iter().take(MAX_BOX_CELLS + 1).map(span).collect()).map(Form::Boxes).unwrap_or_else(|| {
            // (no more of what is thin than it takes: a tree with all of its
            // twigs stiff would stand on them)
            let holding = |least| pcells.iter().filter(|(_, cells)| count(cells) >= least).map(|(q, _)| *q).collect::<Vec<_>>();
            let keys = loop {
                let keys = holding(least);
                feet = Feet::of_whole(keys.iter().copied());
                if least == 1 || feet.bear(com) {
                    break keys;
                }
                least /= 2;
            };
            Form::Grid(SharedShape(std::sync::Arc::new(cells::Grid(cells::Cells::new(PCELL_M, &keys)))), keys)
        });
        Self { form, fill: Fill { structural, least }, feet }
    }

    fn bounds(&self) -> Bounds {
        match &self.form {
            Form::Boxes(b) => Bounds::of(b.iter().copied()),
            Form::Balls(_, keys) | Form::Grid(_, keys) => Bounds::of(keys.iter().map(|&k| (k * RES, k * RES + IVec3::splat(RES - 1)))),
        }
    }

    fn cells(&self) -> usize {
        match &self.form {
            Form::Boxes(b) => b.len(),
            Form::Balls(_, keys) | Form::Grid(_, keys) => keys.len(),
        }
    }
}

fn mirror_bounds(b: &VoxelBody, bounds: &Bounds) -> (Vec3, Vec3) {
    mirror_bounds_at(b.pos, b.rot, bounds)
}

fn mirror_bounds_at(pos: Vec3, rot: glam::Quat, &Bounds { lo, hi, .. }: &Bounds) -> (Vec3, Vec3) {
    let centre = pos + rot * ((lo + hi) * 0.5);
    let h = (hi - lo) * 0.5;
    let span = (rot * Vec3::X).abs() * h.x + (rot * Vec3::Y).abs() * h.y + (rot * Vec3::Z).abs() * h.z;
    (centre - span, centre + span)
}

/// A body in at most this many pcells collides as at most [`MAX_BOXES`]
/// boxes, if they enclose little more than its cells.
const MAX_BOX_CELLS: usize = 64;
const MAX_BOXES: usize = 8;

/// The box round two boxes.
fn join(a: Span, b: Span) -> Span {
    (a.0.min(b.0), a.1.max(b.1))
}

/// A few boxes round what these boxes hold (one for each pcell, round the
/// cells in it): rubble, a beam, a slab, an L, a splinter. The two boxes
/// that enclose the least more together are joined first; `None` for a shape
/// that would grow by over an eighth.
fn simplify(mut boxes: Vec<Span>) -> Option<Vec<Span>> {
    if boxes.is_empty() || boxes.len() > MAX_BOX_CELLS {
        return None;
    }
    let volume = |b: Span| (b.1 - b.0 + IVec3::ONE).element_product();
    let mut spare = boxes.iter().map(|&b| volume(b)).sum::<i32>() / 8;
    while boxes.len() > 1 {
        let pairs = (1..boxes.len()).flat_map(|j| (0..j).map(move |i| (i, j)));
        let (added, i, j) = pairs.map(|(i, j)| (volume(join(boxes[i], boxes[j])) - volume(boxes[i]) - volume(boxes[j]), i, j)).min()?;
        if added > 0 {
            if boxes.len() <= MAX_BOXES {
                break;
            }
            spare -= added;
            if spare < 0 {
                return None;
            }
        }
        boxes[i] = join(boxes[i], boxes[j]);
        boxes.swap_remove(j);
    }
    Some(boxes)
}

/// The solver iterations a body on a joint gets on top of the usual four.
/// Under a ball 270 times a link, twelve links down, the ball hung 87 cm
/// low with none, 3 cm with 12 and 5 mm with 28.
pub const JOINT_ITERATIONS: usize = 28;
/// A joint snaps under a load it carries for about this long.
pub const SNAP_SECONDS: f32 = 0.1;

impl Physics {
    pub fn new() -> Self {
        let mut pw = PhysicsWorld::new();
        let crowd = std::sync::Arc::default();
        manifolds::configure(&mut pw, std::sync::Arc::clone(&crowd));
        pw.gravity = Vector::new(0.0, -GRAVITY_MS2, 0.0);
        pw.integration_parameters.dt = crate::sim::DT as f32;
        let land = land::Land::new();
        pw.insert_collider(ColliderBuilder::new(land.shape()).friction(0.8).build(), None);
        Self {
            pw,
            land,
            handles: BTreeMap::new(),
            ready: BTreeMap::new(),
            spin: spin::Spin::default(),
            reactions: contacts::Reactions::default(),
            heed: vec![],
            frail: vec![],
            jolts: BTreeMap::new(),
            resting: Vec::new(),
            mechanisms: BTreeMap::new(),
            controls: vec![],
            anchor: None,
            joints: BTreeMap::new(),
            crowd,
            clock: 0,
            stats: PhysicsStats::default(),
        }
    }

    /// Chunks `chunks` came into the world or left it (see [`crate::stream`]).
    pub(crate) fn forget_chunks(&mut self, chunks: &[IVec3]) {
        for &c in chunks {
            self.land.moved(c * CHUNK, (c + 1) * CHUNK - 1);
        }
    }

    /// Bring the terrain collider and the Rapier bodies up to date with the
    /// engine state. Call once per tick, after all edits, before [`Physics::step`].
    pub fn sync(&mut self, world: &World, changes: &[ChangeSet], bodies: &[VoxelBody]) {
        let t = std::time::Instant::now();
        // 1. what the edits made solid or open
        // (a dense edit goes through the same 10 cm again and again, row by
        // row and layer by layer: those seen lately are known)
        const LATELY: usize = 1024;
        const PCELL: u32 = RES.trailing_zeros();
        let place = |b: IVec3| (b.x ^ b.y.wrapping_mul(31) ^ b.z.wrapping_mul(673)) as usize % LATELY;
        let mut lately = vec![(IVec3::MAX, IVec3::MAX); if changes.is_empty() { 0 } else { LATELY }];
        let mut edited: FastMap<IVec3, Span> = FastMap::default();
        let mut note = |lo: IVec3, hi: IVec3| {
            // (a row of 10 cm can go through several blocks)
            for x in lo.x.div_euclid(BLOCK / RES)..=hi.x.div_euclid(BLOCK / RES) {
                let own = (lo.with_x(lo.x.max(x * (BLOCK / RES))), hi.with_x(hi.x.min((x + 1) * (BLOCK / RES) - 1)));
                let cells = (own.0 * RES, (own.1 + 1) * RES - 1);
                edited.entry(own.0.div_euclid(IVec3::splat(BLOCK / RES))).and_modify(|all| *all = join(*all, cells)).or_insert(cells);
            }
        };
        // (they come by the brick, in rows along x: a house that comes loose
        // is a hundred thousand)
        let mut row = (IVec3::MAX, IVec3::MAX);
        for s in changes.iter().filter_map(|cs| cs.swaps.as_deref()).flatten().filter(|s| changes_solidity(s.old, s.new)) {
            if s.brick == row.1 {
                continue;
            }
            if s.brick == row.1 + IVec3::X {
                row.1 = s.brick;
                continue;
            }
            if row.1 != IVec3::MAX {
                note(row.0, row.1);
            }
            row = (s.brick, s.brick);
        }
        if row.1 != IVec3::MAX {
            note(row.0, row.1);
        }
        for run in changes.iter().filter(|cs| cs.swaps.is_none()).flat_map(|cs| cs.runs.iter()) {
            if !changes_solidity(run.old, run.new) {
                continue;
            }
            let lo = IVec3::new(run.start.x >> PCELL, run.start.y >> PCELL, run.start.z >> PCELL);
            let hi = lo.with_x((run.start.x + run.len as i32 - 1) >> PCELL);
            let known = &mut lately[place(lo)];
            if *known == (lo, hi) {
                continue;
            }
            *known = (lo, hi);
            note(lo, hi);
        }
        for (lo, hi) in edited.into_values() {
            self.land.edited(lo, hi);
        }
        // 2. mirror terrain around every body (sleeping ones too: they rest on it)
        let tm = std::time::Instant::now();
        for b in bodies {
            // A tree's crown can dwarf its actual collider. Mirror the
            // terrain around the solid shape.
            let bounds = match (self.handles.get(&b.id), self.ready.get(&b.id)) {
                (Some(h), _) if h.revision == b.revision => h.bounds,
                (_, Some(c)) => c.0.bounds(),
                _ => Bounds::of(std::iter::once((IVec3::ZERO, b.dims - IVec3::ONE))),
            };
            let (bl, bh) = spin::swept_bounds(b, &bounds, mirror_bounds(b, &bounds));
            let m = MARGIN_CELLS + b.linvel.length() / VOXEL_M * crate::sim::DT as f32 * 2.0;
            let block = |p: Vec3| p.floor().as_ivec3().div_euclid(IVec3::splat(BLOCK));
            let around = (block(bl - Vec3::splat(m)), block(bh + Vec3::splat(m)));
            if let Some(h) = self.handles.get_mut(&b.id) {
                if h.around == around {
                    continue;
                }
                h.around = around;
            }
            for z in around.0.z..=around.1.z {
                for y in around.0.y..=around.1.y {
                    for x in around.0.x..=around.1.x {
                        self.land.need(IVec3::new(x, y, z));
                    }
                }
            }
        }
        let disturbed = self.land.refresh(world);
        self.stats.bricks_mirrored = self.land.blocks();
        self.stats.terrain_voxels = self.land.count;
        self.stats.last_mirror_us = tm.elapsed().as_micros() as u64;
        self.stats.max_mirror_us = self.stats.max_mirror_us.max(self.stats.last_mirror_us);
        // 3. bodies: insert new, rebuild changed shapes, drop removed ones
        // (a saved world, or a workshop, comes with a hundred at once)
        let new: Vec<&VoxelBody> = bodies.iter().filter(|b| self.is_another(b)).collect();
        let made = crate::crew::share(&new, |b| Collider::new(b));
        self.ready.extend(new.iter().zip(made).map(|(b, c)| (b.id, (c, b.revision))));
        let live: BTreeSet<u64> = bodies.iter().map(|b| b.id).collect();
        let gone: Vec<u64> = self.handles.keys().filter(|id| !live.contains(id)).copied().collect();
        // (what lay on what goes, or on what is cut, is loose)
        let mut left = vec![];
        let place = |all: &Self, id: u64| all.handles.get(&id).and_then(|h| Some(h.place(all.pw.bodies.get(h.rb)?)));
        for id in gone {
            left.extend(place(self, id));
            self.stir(id);
            let h = self.handles.remove(&id).unwrap();
            self.pw.remove_body(h.rb);
        }
        for b in bodies {
            if self.handles.get(&b.id).is_some_and(|h| h.revision == b.revision) {
                continue;
            }
            if self.shed_body(b) {
                continue;
            }
            left.extend(place(self, b.id));
            if self.patch_body(b) {
                continue;
            }
            if let Some(h) = self.handles.remove(&b.id) {
                self.pw.remove_body(h.rb);
                self.stats.body_rebuilds += 1;
            }
            match self.ready.remove(&b.id) {
                Some((collider, revision)) => {
                    self.take_in(b, &collider, revision);
                    // (it lost a little since the collider was made)
                    if revision == b.revision || self.patch_body(b) {
                        continue;
                    }
                    let h = self.handles.remove(&b.id).unwrap();
                    self.pw.remove_body(h.rb);
                    self.take_in(b, &Collider::new(b), b.revision);
                }
                None => self.take_in(b, &Collider::new(b), b.revision),
            }
        }
        self.stir_beside(&left);
        // 4. The bodies where the land is no longer what it was (their
        // support may have been dug away) look for their contacts again.
        if !disturbed.is_empty() {
            for b in bodies {
                let (bl, bh) = b.world_aabb();
                let near = |&(lo, hi): &Span| bl.cmple(hi.as_vec3() + 3.0).all() && bh.cmpge(lo.as_vec3() - 2.0).all();
                if !disturbed.iter().any(near) {
                    continue;
                }
                self.stir(b.id);
                let Some(rb) = self.handles.get(&b.id).map(|h| h.rb) else { continue };
                for c in self.pw.bodies[rb].colliders().to_vec() {
                    let same = self.pw.colliders[c].shared_shape().clone();
                    self.pw.colliders[c].set_shape(same);
                }
                self.pw.wake_up(rb, true);
            }
        }
        self.stats.last_sync_us = t.elapsed().as_micros() as u64;
        self.stats.max_sync_us = self.stats.max_sync_us.max(self.stats.last_sync_us);
    }

    /// A body with a collider made for `revision` of it.
    fn take_in(&mut self, b: &VoxelBody, collider: &Collider, revision: u64) {
        let rb = self.insert_body(b, collider);
        self.handles.insert(
            b.id,
            Handle {
                rb,
                revision,
                collider_cells: collider.cells(),
                bounds: collider.bounds(),
                fill: collider.fill,
                feet: collider.feet.clone(),
                solid: b.solid,
                around: (IVec3::MAX, IVec3::MIN),
                last: WaterForce::default(),
                rest: b.rest,
                felt: false,
                unbalanced: false,
                settled: false,
                lain: b.lay.ticks,
                bedded: None,
                pre: (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
                pre_pose: Pose::from_parts(Vec3::ZERO, glam::Quat::IDENTITY),
                may_hit: false,
                boxed: matches!(collider.form, Form::Boxes(_)),
                flow: Flow::No,
                jointed: false,
            },
        );
        if let Some(bed) = &b.bedded {
            self.bed(b.id, bed.clone());
        }
    }

    /// The collider of body `id`, worked out ahead for this revision of it.
    pub(crate) fn set_ready(&mut self, id: u64, collider: Collider, revision: u64) {
        self.ready.insert(id, (collider, revision));
    }

    /// Does it take a new collider for what the body is now, and is there none
    /// yet? (Not where a little was taken out of it, or only leaves.)
    fn is_another(&self, b: &VoxelBody) -> bool {
        let follows = |was: u64| was == b.revision || b.only_cut_since(was);
        if self.ready.get(&b.id).is_some_and(|r| follows(r.1)) {
            return false;
        }
        let Some(h) = self.handles.get(&b.id) else { return true };
        !(follows(h.revision) && !h.boxed || h.revision == b.revision || h.sheds(b))
    }

    /// A carve only removes material. An occupied collider cell can disappear
    /// where something was taken out; nothing else changes unless what is left
    /// of them no longer bears the body.
    fn patch_body(&mut self, b: &VoxelBody) -> bool {
        self.stir(b.id);
        let Some(h) = self.handles.get_mut(&b.id) else { return false };
        let Some(cut) = b.cut_since(h.revision) else { return false };
        let rb = &mut self.pw.bodies[h.rb];
        // (a box collider is built again)
        let Some(cells::Grid(cells)) = self.pw.colliders[rb.colliders()[0]].shape_mut().as_shape_mut() else { return false };
        let gone: Vec<_> = cut.iter().filter(|q| cells.has(**q) && !h.fill.holds(b, **q)).map(|q| (*q, false)).collect();
        cells.change(&gone);
        h.collider_cells -= gone.len();
        if h.feet.0.iter().any(|foot| !cells.has(foot.0)) {
            h.feet = Feet::of_whole(b.cells.places().filter(|&q| cells.has(q)));
        }
        if !h.feet.bear(b.mass.com) {
            return false;
        }
        rb.set_additional_mass_properties(MassProperties::with_inertia_matrix(b.mass.com * VOXEL_M, b.mass.mass_kg, b.mass.inertia), true);
        rb.recompute_mass_properties_from_colliders(&self.pw.colliders);
        rb.set_linvel(b.linvel, true);
        rb.set_angvel(b.angvel, true);
        h.revision = b.revision;
        true
    }

    /// A piece that only lost leaves ([`Handle::sheds`]): just its weight
    /// changes, without waking it.
    fn shed_body(&mut self, b: &VoxelBody) -> bool {
        let Some(h) = self.handles.get_mut(&b.id) else { return false };
        if !h.sheds(b) {
            return false;
        }
        let rb = &mut self.pw.bodies[h.rb];
        rb.set_additional_mass_properties(MassProperties::with_inertia_matrix(b.mass.com * VOXEL_M, b.mass.mass_kg, b.mass.inertia), false);
        rb.recompute_mass_properties_from_colliders(&self.pw.colliders);
        if !rb.is_sleeping() {
            rb.set_linvel(b.linvel, false);
        }
        h.revision = b.revision;
        true
    }

    /// Let `b` rest, or stir again. The far end of something long quivers
    /// on its contacts enough to keep it awake for good, though it goes
    /// nowhere: once it has lain still a while it may sleep at a looser
    /// threshold, which the solver applies so that what lies on it and
    /// under it stays in step. Not in water, which carries it.
    pub(crate) fn settle(&mut self, b: &VoxelBody, rests: bool) {
        let Some(h) = self.handles.get_mut(&b.id) else { return };
        // (it may have been stirred since)
        h.lain = if b.bedded.is_some() && h.bedded.is_none() { bed::STIRRED } else { b.lay.ticks };
        if self.mechanisms.contains_key(&b.id) {
            return;
        }
        let rests = rests && h.last.submerged == 0.0;
        if h.settled == rests || (!rests && b.still > 0) {
            return;
        }
        h.settled = rests;
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let act = rb.activation_mut();
        let k = if rests { SETTLED } else { 1.0 };
        act.normalized_linear_threshold = SLEEP_LINEAR_MS * k;
        act.angular_threshold = SLEEP_ANGULAR * k;
    }

    /// Let `b`, a clod of earth, flow or come to rest.
    pub(crate) fn flow(&mut self, b: &VoxelBody, flow: Flow) {
        if flow != Flow::No {
            self.stir(b.id);
        }
        let Some(h) = self.handles.get_mut(&b.id).filter(|h| h.flow != flow) else { return };
        if flow == Flow::No {
            // (it gets its own shape back)
            h.revision = u64::MAX;
            return;
        }
        h.flow = flow;
        let runs = flow == Flow::Runs;
        let radius = grain(b.solid) * VOXEL_M;
        let (friction, rule) = if runs { (SLIPS, CoefficientCombineRule::Min) } else { (FRICTION, CoefficientCombineRule::Average) };
        for (k, c) in self.pw.bodies[h.rb].colliders().to_vec().into_iter().enumerate() {
            let c = &mut self.pw.colliders[c];
            c.set_enabled(k == 0);
            c.set_shape(SharedShape::ball(radius));
            c.set_translation_wrt_parent(b.mass.com * VOXEL_M);
            c.set_friction(friction);
            c.set_friction_combine_rule(rule);
            let hooks = c.active_hooks() - ActiveHooks::MODIFY_SOLVER_CONTACTS;
            c.set_active_hooks(if runs { hooks | ActiveHooks::MODIFY_SOLVER_CONTACTS } else { hooks });
        }
        let rb = &mut self.pw.bodies[h.rb];
        rb.set_angular_damping(if runs { KNEADS } else { 0.0 });
        rb.lock_rotations(!runs, runs);
        if !runs {
            // (what it has of it would go on for good)
            rb.set_angvel(Vec3::ZERO, false);
        }
    }

    /// Turn body `id` a little faster, about `pivot` (global cells).
    pub(crate) fn urge(&mut self, id: u64, dw: Vec3, pivot: Vec3) {
        self.stir(id);
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let arm = rb.center_of_mass() - pivot * VOXEL_M;
        rb.set_angvel(rb.angvel() + dw, true);
        rb.set_linvel(rb.linvel() + dw.cross(arm), true);
    }

    fn insert_body(&mut self, b: &VoxelBody, collider: &Collider) -> RigidBodyHandle {
        let mp = MassProperties::with_inertia_matrix(b.mass.com * VOXEL_M, b.mass.mass_kg, b.mass.inertia);
        let rb = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(b.position_m(), b.rot))
            .linvel(b.linvel)
            .angvel(b.angvel)
            .sleeping(b.sleeping)
            .additional_mass_properties(mp)
            .user_data(b.id as u128)
            .build();
        let h = self.pw.insert_body(rb);
        // rest sooner: pieces in a pile jostle each other for seconds below
        // Rapier's default thresholds (5 cm/s, 0.5 rad/s)
        let act = self.pw.bodies[h].activation_mut();
        act.normalized_linear_threshold = SLEEP_LINEAR_MS;
        act.angular_threshold = SLEEP_ANGULAR;
        act.time_since_can_sleep = b.drowsy_s;
        // a piece made of a few boxes is those boxes to the solver too,
        // which finds their contacts ten times sooner than those of a grid
        // of cells (1000 pieces of rubble: 16 ms a step to 1.5 ms)
        let cols = match &collider.form {
            Form::Boxes(boxes) => boxes
                .iter()
                .map(|&(lo, hi)| {
                    let (lo, hi) = (lo.as_vec3() * VOXEL_M, (hi + IVec3::ONE).as_vec3() * VOXEL_M);
                    let half = (hi - lo) * 0.5;
                    ColliderBuilder::cuboid(half.x, half.y, half.z).translation((lo + hi) * 0.5)
                })
                .collect(),
            Form::Balls(balls, _) => balls.iter().map(|&(at, r)| ColliderBuilder::ball(r).translation(at)).collect(),
            Form::Grid(shape, _) => vec![ColliderBuilder::new(shape.clone())],
        };
        for col in cols {
            let c = self.pw.insert_collider(col.density(0.0).friction(FRICTION).restitution(0.05).build(), Some(h));
            if b.sleeping {
                self.pw.colliders[c].set_active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS);
                self.resting.push(c);
            }
        }
        // Controls can arrive in the same tick as the body, before the
        // solver would normally refresh its inertia and centre.
        self.pw.bodies[h].recompute_mass_properties_from_colliders(&self.pw.colliders);
        h
    }

    /// The forces of the water, set as the bodies' user force and torque for
    /// the next step (what they are: [`crate::water`]).
    pub fn apply_water(&mut self, water: &crate::water::Water, bodies: &[VoxelBody]) -> Vec<WaterForce> {
        let g = -self.pw.gravity.y;
        let mut out = Vec::with_capacity(bodies.len());
        for b in bodies {
            let wf = water.force_on(b.id).unwrap_or_default();
            out.push(wf);
            if wf.submerged > 0.0 {
                self.stir(b.id);
            }
            let Some(h) = self.handles.get_mut(&b.id) else { continue };
            let asleep = self.pw.bodies.get(h.rb).is_some_and(RigidBody::is_sleeping);
            // (one that comes asleep from a save that does not say was so
            // under just the force it gets, though in the first step the
            // water has none for it yet)
            let known = h.rest == Some(wf) || (asleep && h.rest.is_none());
            if wf == h.last && known && (wf == WaterForce::default() || !h.unbalanced) {
                continue;
            }
            let Some(cols) = self.pw.bodies.get(h.rb).map(|rb| rb.colliders().to_vec()).filter(|c| !c.is_empty()) else { continue };
            let touching = cols.iter().any(|&col| self.pw.narrow_phase.contact_pairs_with(col).any(|c| c.has_any_active_contact()));
            let rb = &mut self.pw.bodies[h.rb];
            let vol = b.solid as f32 * VOXEL_M.powi(3);
            // A sleeping body wakes when the water around it is no longer
            // what it came to rest in, however slowly that came about, or
            // when it was put to sleep mid-bob: in water, touching nothing,
            // forces out of balance. (A stone resting on a river bed is
            // touching and may sleep. What one from a save touches is not
            // known until it wakes.)
            let weight = b.mass.mass_kg * g;
            h.felt |= !asleep;
            let rest = *h.rest.get_or_insert(wf);
            let unbalanced = h.felt && wf.submerged > 0.0 && !touching && (wf.force.y - weight).abs() > 0.02 * weight;
            let changed = wf.stirs(&rest, b, h.jointed);
            let wake = (wf.submerged - rest.submerged).abs() > 0.02 * vol || (asleep && (unbalanced || changed));
            if wake || !asleep {
                h.rest = Some(wf);
            }
            h.unbalanced = unbalanced;
            rb.reset_forces(false);
            rb.reset_torques(false);
            rb.add_force(wf.force, wake);
            rb.add_torque(wf.torque, wake);
            h.last = wf;
        }
        out
    }

    pub fn step(&mut self) {
        self.step_falling(None, &[]);
    }

    /// One step in which the bodies `falling` (id, height of the stump in
    /// cells, ticks on its way) pass the branches of the trees of `world`, and
    /// flowing earth goes down its slopes.
    pub(crate) fn step_falling(&mut self, world: Option<&World>, falling: &[(u64, f32, u64)]) {
        let t = std::time::Instant::now();
        self.stir_ahead();
        let trees: Vec<_> = falling
            .iter()
            .filter_map(|&(id, stump, age)| Some((self.handles.get(&id)?.rb, stump, age)))
            .flat_map(|(rb, stump, age)| self.pw.bodies[rb].colliders().iter().map(move |&c| (c, stump, age)).collect::<Vec<_>>())
            .collect();
        let flows = world.is_some() && self.handles.values().any(|h| h.flow == Flow::Runs);
        for &(c, ..) in &trees {
            let flags = self.pw.colliders[c].active_hooks();
            self.pw.colliders[c].set_active_hooks(flags | ActiveHooks::MODIFY_SOLVER_CONTACTS);
        }
        for (h, f, m) in &mut self.controls {
            if let Some(rb) = self.pw.bodies.get_mut(*h) {
                let was = (rb.user_force(), rb.user_torque());
                rb.add_force(*f, true);
                rb.add_torque(*m, true);
                (*f, *m) = was;
            }
        }
        let dt = self.pw.integration_parameters.dt;
        let awake = self.handles.values().filter(|h| self.pw.bodies.get(h.rb).is_some_and(|rb| !rb.is_sleeping())).count();
        let count = spin::slices(&self.pw, &self.handles);
        // Keep the last tick's contacts even when one pass suffices.
        // Fracture can replace the colliders before impacts are queried.
        let mut reactions = contacts::Reactions::default();
        let (mut felt, swung) = (self.at_ease(), self.swinging());
        self.pw.integration_parameters.dt = dt / count as f32;
        // The solver's steps are as long as they are, however many passes
        // there are to look for contacts again: these share the steps of a
        // tick, so that one chip or wheel that turns fast does not have a
        // whole heap and every chain solved over again.
        let whole = self.pw.integration_parameters.num_solver_iterations;
        let some = manifolds::take_care(&mut self.pw, &self.crowd, awake);
        let share = |steps: usize| steps.div_ceil(count).next_power_of_two();
        let (steps, jointed) = (share(some), share(whole + JOINT_ITERATIONS));
        self.pw.integration_parameters.num_solver_iterations = steps;
        for _ in 0..count {
            for (&id, h) in &mut self.handles {
                let params = &self.pw.integration_parameters;
                // (to change a body is told to the solver, and looked into
                // there: nothing about one that is ground changes)
                if let Some(rb) = self.pw.bodies.get(h.rb).filter(|_| h.bedded.is_some()) {
                    h.note(rb);
                    continue;
                }
                let rb = &mut self.pw.bodies[h.rb];
                h.prepare_contact(rb);
                let n = if h.jointed { jointed } else { steps };
                rb.set_additional_solver_iterations(n - steps);
                let fixed_axis = self.mechanisms.get(&id).is_some_and(|m| m.world_axis.is_some());
                self.spin.begin(h.rb, rb, params.dt, n, fixed_axis);
            }
            if !(self.resting.is_empty() && trees.is_empty() && !flows && self.mechanisms.is_empty()) {
                let contacts = Contacts { world, trees: &trees, mechanisms: &self.mechanisms };
                crate::crew::solve(|| self.pw.step_with_events(&contacts, &()));
                for c in self.resting.drain(..) {
                    if let Some(col) = self.pw.colliders.get_mut(c) {
                        col.set_active_hooks(col.active_hooks() - ActiveHooks::FILTER_CONTACT_PAIRS);
                    }
                }
            } else {
                crate::crew::solve(|| self.pw.step());
            }
            self.spin.end(&mut self.pw.bodies);
            for hit in self.step_impacts() {
                reactions.hit(hit);
            }
            self.feel_contacts(&mut felt);
            for (&id, &(h, ..)) in &self.joints {
                if let Some(j) = self.pw.impulse_joints.get(h) {
                    *reactions.impulses.entry(id).or_default() += joint_impulse(j) * jointed as f32;
                }
            }
        }
        self.pw.integration_parameters.dt = dt;
        self.pw.integration_parameters.num_solver_iterations = whole;
        self.reactions = reactions;
        self.jolts = self.jolted(felt, &swung, dt);
        self.tend_beds(falling, dt / count as f32);
        self.clock += 1;

        for (h, f, m) in self.controls.drain(..).rev() {
            if let Some(rb) = self.pw.bodies.get_mut(h) {
                rb.reset_forces(false);
                rb.reset_torques(false);
                rb.add_force(f, false);
                rb.add_torque(m, false);
            }
        }
        self.stats.last_step_us = t.elapsed().as_micros() as u64;
    }

    /// Rapier's joints follow `joints` (sorted by id): new ones are made,
    /// cut ones removed, and one whose body was built again or whose end
    /// moved to another part is tied again.
    pub(crate) fn sync_joints(&mut self, joints: &[crate::joint::Joint], bodies: &[VoxelBody]) {
        use crate::joint::End;
        if joints.is_empty() && self.joints.is_empty() {
            return;
        }
        let gone: Vec<u64> = self.joints.keys().filter(|id| joints.binary_search_by_key(id, |j| &j.id).is_err()).copied().collect();
        let mut topology_changed = !gone.is_empty();
        for id in gone {
            let (h, ..) = self.joints.remove(&id).unwrap();
            self.pw.remove_impulse_joint(h);
        }
        let cm = VOXEL_M;
        for j in joints {
            // the body and the point on it, in its frame (m), of each end
            let mut ends = [(RigidBodyHandle::invalid(), Vec3::ZERO); 2];
            let mut whole = true;
            for (end, of) in ends.iter_mut().zip(j.ends) {
                *end = match of {
                    End::World(p) => {
                        let fixed = *self.anchor.get_or_insert_with(|| self.pw.insert_body(RigidBodyBuilder::fixed().build()));
                        (fixed, p * cm)
                    }
                    End::Body { id, at } => match (self.handles.get(&id), bodies.binary_search_by_key(&id, |b| b.id)) {
                        (Some(h), Ok(i)) => (h.rb, (at - bodies[i].pattern.as_vec3()) * cm),
                        _ => {
                            whole = false;
                            continue;
                        }
                    },
                };
            }
            if whole && j.kind == crate::joint::JointKind::Rope {
                self.rope_friction(ends, j);
            }
            let rbs = [ends[0].0, ends[1].0];
            if let Some((h, was, made)) = self.joints.get_mut(&j.id) {
                let same = |a: &crate::joint::Joint, b: &crate::joint::Joint| (a.ends, a.length, a.kind, a.drive) == (b.ends, b.length, b.kind, b.drive);
                if whole && *was == rbs && same(made, j) && self.pw.impulse_joints.get(*h).is_some() {
                    if j.kind == crate::joint::JointKind::Ball && made.load != j.load {
                        if let Some(ij) = self.pw.impulse_joints.get_mut(*h, false) {
                            Self::bearing(&mut ij.data, j.load);
                            made.load = j.load;
                        }
                    }
                    continue;
                }
                let h = *h;
                topology_changed = true;
                self.joints.remove(&j.id);
                self.pw.remove_impulse_joint(h);
            }
            if !whole {
                continue;
            }
            let data = self.joint_data(j, ends);
            topology_changed = true;
            let h = self.pw.insert_impulse_joint(rbs[0], rbs[1], data);
            self.joints.insert(j.id, (h, rbs, *j));
        }
        // A heavy weight on a chain of light links pulled every
        // second joint open: the solver's few iterations do not carry a load
        // through many joints. What is jointed gets more of them.
        if topology_changed {
            let jointed: BTreeSet<_> = joints
                .iter()
                .flat_map(|j| j.ends)
                .filter_map(|end| match end {
                    End::Body { id, .. } => Some(id),
                    _ => None,
                })
                .collect();
            let suspended = crate::joint::suspended(joints);
            let old = std::mem::replace(&mut self.mechanisms, Mechanism::collect(joints, bodies));
            jointed.iter().for_each(|&id| self.stir(id));
            for (&id, h) in &mut self.handles {
                h.jointed = jointed.contains(&id);
                let machine = self.mechanisms.get(&id);
                if machine.is_some() || old.contains_key(&id) {
                    Mechanism::configure(&mut self.pw, h, machine);
                }
                let Some(rb) = self.pw.bodies.get_mut(h.rb) else { continue };
                // The mass term of Rayleigh damping models losses of the
                // whole suspension. The angular term in the joint acts on
                // bending alone and cannot damp a common pendulum mode.
                let rate = if suspended.contains(&id) { 0.16 } else { 0.0 };
                if rb.linear_damping() != rate {
                    rb.set_linear_damping(rate);
                    rb.set_angular_damping(rate);
                }
            }
        }
    }

    /// A taut cord bends at both attachments. At one pin, compare
    /// the velocity of the opposite end with the velocity the pin's
    /// frame would have at that same point. Its transverse component
    /// is the cord's relative angular speed times its length.
    ///
    /// Applying opposite impulses at that common point supplies the
    /// reaction couple at the pin and preserves both linear and angular
    /// momentum of a free pair. Limit each impulse to the slip it can
    /// remove, including the rotational inertia of both bodies.
    fn rope_friction(&mut self, ends: [(RigidBodyHandle, Vec3); 2], j: &crate::joint::Joint) {
        if j.load <= 0.0 {
            return;
        }
        let [(a, _), (b, _)] = ends;
        let bodies = &mut self.pw.bodies;
        if [a, b].iter().all(|&h| !bodies[h].is_dynamic() || bodies[h].is_sleeping()) {
            return;
        }
        let points = ends.map(|(h, p)| {
            let pose = bodies[h].position();
            pose.translation + pose.rotation * p
        });
        let delta = points[1] - points[0];
        let length = delta.length();
        if length <= f32::EPSILON || length + self.pw.integration_parameters.allowed_linear_error() < j.length * VOXEL_M {
            return;
        }
        let axis = delta / length;
        let (torque, damping) = Self::bearing_resistance(j.load);
        for point in points {
            let velocity = bodies[b].velocity_at_point(point) - bodies[a].velocity_at_point(point);
            let slip = velocity - axis * velocity.dot(axis);
            let Some(dir) = slip.try_normalize() else { continue };
            let inv_mass = Self::point_inverse_mass(&bodies[a], point, dir) + Self::point_inverse_mass(&bodies[b], point, dir);
            if inv_mass <= 0. {
                continue;
            }
            let speed = slip.length();
            let force = (damping * speed / length).min(torque) / length;
            let impulse = dir * (force * crate::sim::DT as f32).min(speed / inv_mass);
            bodies[a].apply_impulse_at_point(impulse, point, false);
            bodies[b].apply_impulse_at_point(-impulse, point, false);
        }
    }

    fn point_inverse_mass(rb: &RigidBody, point: Vec3, dir: Vec3) -> f32 {
        let mp = rb.mass_properties();
        let lever = (point - rb.center_of_mass()).cross(dir);
        mp.local_mprops.inv_mass + lever.dot(mp.effective_world_inv_inertia * lever)
    }

    /// Maximum dry torque and its viscous slope near zero slip. A
    /// contact half a physics cell from the pivot carries half the
    /// normal load tangentially. The transition is at 5 mm/s.
    fn bearing_resistance(load: f32) -> (f32, f32) {
        let radius = PCELL_M * 0.5;
        let limit = 0.5 * load * radius;
        (limit, limit * radius / 0.005)
    }

    fn bearing(data: &mut GenericJoint, load: f32) {
        let (limit, damping) = Self::bearing_resistance(load);
        for axis in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] {
            data.set_motor_model(axis, MotorModel::ForceBased).set_motor_velocity(axis, 0.0, damping).set_motor_max_force(axis, limit);
        }
    }

    /// Rapier's joint for `j` between `ends` (body, point on it in m).
    fn joint_data(&self, j: &crate::joint::Joint, ends: [(RigidBodyHandle, Vec3); 2]) -> GenericJoint {
        use crate::joint::{Drive, JointKind};
        let (p1, p2) = (ends[0].1, ends[1].1);
        let mut data: GenericJoint = match j.kind {
            JointKind::Rope => RopeJointBuilder::new(j.length * VOXEL_M).build().into(),
            JointKind::Ball => SphericalJointBuilder::new().build().into(),
            JointKind::Hinge => RevoluteJointBuilder::new(Vector::X).build().into(),
            JointKind::Weld => FixedJointBuilder::new().build().into(),
            JointKind::Slider => {
                let d = j.length * VOXEL_M;
                PrismaticJointBuilder::new(Vec3::X).limits([-d, d]).build().into()
            }
            JointKind::Spring => {
                let Drive::Elastic { stiffness, damping } = j.drive else { unreachable!("a spring needs elasticity") };
                SpringJointBuilder::new(j.length * VOXEL_M, stiffness, damping).build().into()
            }
        };
        match j.kind {
            JointKind::Hinge | JointKind::Slider => {
                // Use the same transverse axes on both ends, including
                // when an already rotated body is fitted to a rail.
                let frame = glam::Quat::from_rotation_arc(Vec3::X, j.axis);
                data.set_local_frame1(Pose::from_parts(p1, j.frames[0] * frame)).set_local_frame2(Pose::from_parts(p2, j.frames[1] * frame));
                let axis = if j.kind == JointKind::Hinge { JointAxis::AngX } else { JointAxis::LinX };
                match j.drive {
                    Drive::Free => {}
                    Drive::Motor { speed, limit } => {
                        data.set_motor_velocity(axis, speed, MOTOR_GRIP).set_motor_max_force(axis, limit);
                    }
                    Drive::Elastic { stiffness, damping } => {
                        data.set_motor_model(axis, MotorModel::ForceBased).set_motor_position(axis, 0.0, stiffness, damping);
                    }
                }
            }
            JointKind::Weld => {
                data.set_local_frame1(Pose::from_parts(p1, j.frames[0])).set_local_frame2(Pose::from_parts(p2, j.frames[1]));
            }
            _ => {
                data.set_local_anchor1(p1).set_local_anchor2(p2);
            }
        }
        // What a joint holds together does not also push itself
        // apart: a ring through a ring, a pin in its socket overlap as
        // colliders of 10 cm blocks. (What hangs on a rope can still hit
        // what it hangs from.)
        if !matches!(j.kind, JointKind::Rope | JointKind::Spring) {
            data.set_contacts_enabled(false);
        }
        // A ball and socket can rotate in every direction but their
        // surfaces rub. Solve the resistance in the joint, against relative
        // motion, so both bodies get equal and opposite torques.
        if j.kind == JointKind::Ball {
            Self::bearing(&mut data, j.load);
        }
        data
    }

    /// The joints that carried more than their strength on average over
    /// [`SNAP_SECONDS`]. (Solved stiffly, a line that comes taut stops its
    /// load in one step, a shock no rope takes that fast: it gives a little
    /// and spreads it.)
    pub(crate) fn torn_joints(&self, joints: &mut [crate::joint::Joint]) -> Vec<u64> {
        let dt = crate::sim::DT as f32;
        let mut torn = vec![];
        for j in joints {
            let Some(impulse) = self.reactions.impulses.get(&j.id) else { continue };
            j.load += (impulse / dt - j.load) * (dt / SNAP_SECONDS);
            if j.strength > 0.0 && j.load > j.strength {
                torn.push(j.id);
            }
        }
        torn
    }

    /// Copy poses, velocities and sleep state back into the engine bodies.
    pub fn read_back(&self, bodies: &mut [VoxelBody]) {
        for b in bodies.iter_mut() {
            let Some(h) = self.handles.get(&b.id) else { continue };
            let rb = &self.pw.bodies[h.rb];
            b.prev_pos = b.pos;
            b.prev_rot = b.rot;
            let pose = rb.position();
            b.pos = pose.translation / VOXEL_M;
            b.origin_m = pose.translation;
            b.rot = pose.rotation;
            b.linvel = rb.linvel();
            b.angvel = rb.angvel();
            b.sleeping = rb.is_sleeping();
            b.drowsy_s = rb.activation().time_since_can_sleep;
            b.rest = h.rest;
            if b.bedded.is_some() && h.bedded.is_none() {
                b.lay.ticks = bed::STIRRED;
            }
            if b.bedded != h.bedded {
                b.bedded.clone_from(&h.bedded);
            }
        }
    }

    /// Is the terrain collider what `world` makes of it now?
    pub fn terrain_in_sync(&self, world: &World) -> bool {
        self.land.is_true_to(world)
    }

    /// Ray against a body's Rapier collider (world cells in, t in cells).
    pub fn cast_ray_body(&self, id: u64, o: Vec3, d: Vec3, max_t: f32) -> Option<f32> {
        let h = self.handles.get(&id)?;
        let rb = &self.pw.bodies[h.rb];
        let ray = Ray::new(o * VOXEL_M, d);
        // the collider sits at the body origin; use the body pose so the query is
        // valid even before the next step propagates a teleport
        let hit = |c: &ColliderHandle| {
            let col = &self.pw.colliders[*c];
            let pose = col.position_wrt_parent().map_or(*rb.position(), |local| *rb.position() * *local);
            col.shape().cast_ray(&pose, &ray, max_t * VOXEL_M, true)
        };
        rb.colliders().iter().filter_map(hit).min_by(f32::total_cmp).map(|t| t / VOXEL_M)
    }

    /// What the bodies within `reach` of `eye` collide as, where they are now
    /// (all of them without an eye).
    pub(crate) fn shells(&self, eye: Option<Vec3>, reach: f32) -> Shells {
        let round = eye.map(|eye| Aabb::from_half_extents(eye * VOXEL_M, Vec3::splat(reach * VOXEL_M)));
        let mut out = vec![];
        for (&id, h) in &self.handles {
            let Some(rb) = self.pw.bodies.get(h.rb) else { continue };
            for col in rb.colliders().iter().map(|&c| &self.pw.colliders[c]).filter(|c| c.is_enabled()) {
                let bounds = col.compute_aabb();
                if round.is_none_or(|r| r.intersects(&bounds)) {
                    out.push(Shell { id, bounds, pose: *col.position(), shape: col.shared_shape().clone() });
                }
            }
        }
        Shells(out)
    }

    /// The bodies whose bounds overlap the box [`min`, `max`] (world cells).
    pub fn bodies_near(&self, min: Vec3, max: Vec3) -> Vec<u64> {
        let aabb = Aabb::new(min * VOXEL_M, max * VOXEL_M);
        let near = |h: &Handle| {
            let rb = self.pw.bodies.get(h.rb)?;
            Some(rb.colliders().iter().any(|&c| self.pw.colliders[c].compute_aabb().intersects(&aabb)))
        };
        self.handles.iter().filter(|(_, h)| near(h) == Some(true)).map(|(&id, _)| id).collect()
    }

    /// First body (by id) whose collider overlaps the box [`min`, `max`]
    /// (world cells), e.g. the walking player.
    pub fn body_in_box(&self, min: Vec3, max: Vec3) -> Option<u64> {
        self.which_in_box(self.handles.keys().copied(), min, max)
    }

    /// The first of `ids` whose collider overlaps the box, as
    /// [`Self::body_in_box`].
    pub fn which_in_box(&self, ids: impl IntoIterator<Item = u64>, min: Vec3, max: Vec3) -> Option<u64> {
        let cm = VOXEL_M;
        let (lo, hi) = (min * cm, max * cm);
        let shape = rapier3d::parry::shape::Cuboid::new((hi - lo) * 0.5);
        let pose = Pose::from_translation((lo + hi) * 0.5);
        let aabb = Aabb::new(lo, hi);
        for id in ids {
            let Some(rb) = self.handles.get(&id).and_then(|h| self.pw.bodies.get(h.rb)) else { continue };
            let hit = rb
                .colliders()
                .iter()
                .map(|&c| &self.pw.colliders[c])
                .any(|col| col.compute_aabb().intersects(&aabb) && manifolds::overlap(&pose, &shape, col.position(), col.shape()));
            if hit {
                return Some(id);
            }
        }
        None
    }

    /// The walking player leans on body `id` at `at` (global cells) towards
    /// `dir` (unit), walking at `speed` m/s: an impulse of at most
    /// [`PUSH_FORCE_N`] for one tick, and never more than brings the body's
    /// point of contact up to the walking speed. Light pieces go along at
    /// walking pace, a trunk barely moves.
    pub fn push(&mut self, id: u64, at: Vec3, dir: Vec3, speed: f32) {
        self.stir(id);
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let point = at * VOXEL_M;
        let along = rb.velocity_at_point(point).dot(dir);
        let mass = Self::point_inverse_mass(rb, point, dir).recip();
        let need = (speed - along).max(0.0) * mass;
        let j = need.min(PUSH_FORCE_N * crate::sim::DT as f32);
        if j > 0.0 {
            rb.apply_impulse_at_point(dir * j, point, true);
        }
    }

    /// Pull body `id` by its point `at` towards `target` (both global
    /// cells) with at most `force` N for one tick: the point is brought
    /// towards the target in about 0.15 s, never faster than 8 m/s. A
    /// light piece follows the target, a heavy one is only tugged, so a
    /// hanging weight can be swung.
    pub fn pull(&mut self, id: u64, at: Vec3, target: Vec3, force: f32) {
        self.stir(id);
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        if !force.is_finite() || force <= 0.0 || !at.is_finite() || !target.is_finite() {
            return;
        }
        let dt = crate::sim::DT as f32;
        let point = at * VOXEL_M;
        let arm = point - rb.center_of_mass();
        // A hand has a finite contact patch. Resist turning with a couple
        // limited by the grip force acting over five centimetres.
        let mass = rb.mass_properties();
        let spin = rb.angvel();
        let momentum = mass.effective_angular_inertia() * spin + arm.cross(spin.cross(arm)) * rb.mass();
        let couple = (-momentum / (0.15 + dt)).clamp_length_max(force * 0.05);
        // A point moves both with the centre of mass and around it. Solve
        // the full 3D point response, including cross-axis coupling, before
        // applying the force limit. Using the body's mass here instead can
        // reverse and amplify the velocity at a corner on every tick.
        let response = |j: Vec3| mass.effective_inv_mass * j + (mass.effective_world_inv_inertia * arm.cross(j)).cross(arm);
        let k = glam::Mat3::from_cols(response(Vec3::X), response(Vec3::Y), response(Vec3::Z));
        if k.determinant() <= 0.0 {
            return;
        }
        let want = ((target * VOXEL_M - point) / 0.15).clamp_length_max(8.0);
        let dv = want - rb.velocity_at_point(point);
        let accel = dv / dt - self.pw.gravity - (mass.effective_world_inv_inertia * couple).cross(arm);
        let f = (k.inverse() * accel).clamp_length_max(force);
        let torque = arm.cross(f) + couple;
        if f.is_finite() && torque.is_finite() {
            self.controls.push((h.rb, f, torque));
        }
    }

    /// The player holds body `id` with its centre of mass at `target` (global
    /// cells): a [`Self::pull`] with at most [`HOLD_FORCE_N`] plus its
    /// weight, up to [`HOLD_MAX_KG`]. Heavier bodies are only dragged.
    pub fn hold(&mut self, id: u64, target: Vec3) {
        let Some(rb) = self.handles.get(&id).and_then(|h| self.pw.bodies.get(h.rb)) else { return };
        let limit = HOLD_FORCE_N + rb.mass().min(HOLD_MAX_KG) * self.pw.gravity.length();
        self.pull(id, rb.center_of_mass() / VOXEL_M, target, limit);
    }

    /// Advance the boat by an impulse at the centre of mass, leaving
    /// heave, roll, current and collisions to the ordinary water solver.
    pub(crate) fn row(&mut self, b: &VoxelBody, immersion: f32, throttle: i8, turn: i8, brake: bool) {
        let Some(h) = self.handles.get(&b.id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        if immersion < 0.025 || (b.rot * Vec3::Y).y < 0.35 {
            return;
        }
        let dt = crate::sim::DT as f32;
        let bow = b.bow();
        let right = bow.cross(Vec3::Y);
        let v = rb.linvel();
        let power = (immersion * 4.0).min(1.0);
        let input = f32::from(throttle.clamp(-100, 100)) / 100.0;
        let rudder = f32::from(turn.clamp(-100, 100)) / 100.0;
        let drive = if brake { -v.dot(bow) * 10.0 } else { input * if input >= 0.0 { 10.5 } else { 6.0 } };
        let acceleration = bow * drive.clamp(-14.0, 14.0) - right * (v.dot(right) * 4.0).clamp(-7.0, 7.0);
        if acceleration.length_squared() > 0.0001 {
            let j = acceleration * (rb.mass() * dt * power);
            rb.apply_impulse(j, true);
        }
        let spin = rb.angvel();
        let yaw = (-rudder * 1.9 - spin.y) * (8.0 * dt * power);
        if yaw.abs() > 0.0001 {
            rb.set_angvel(spin + Vec3::Y * yaw.clamp(-0.22, 0.22), true);
        }
    }

    /// Pull only on the taut part of the line. The cap is a force, so
    /// large loads accelerate less and cannot be snapped to the player.
    pub(crate) fn tow(&mut self, id: u64, hand: Vec3, length_m: f32) {
        self.stir(id);
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let arm = hand * VOXEL_M - rb.center_of_mass();
        let gap = arm.length() - length_m.clamp(0.5, 20.0);
        if gap <= 0.0 || !gap.is_finite() {
            return;
        }
        let dir = arm.normalize_or_zero();
        let want = (gap * 6.0).min(6.0);
        let impulse = ((want - rb.linvel().dot(dir)) * rb.mass()).clamp(0.0, 12500.0 * crate::sim::DT as f32);
        if impulse > 0.0 {
            rb.apply_impulse(dir * impulse, true);
        }
    }

    /// Throw body `id` along `dir` (unit) at up to `speed` m/s, with at most
    /// [`THROW_IMPULSE_NS`].
    pub fn throw(&mut self, id: u64, dir: Vec3, speed: f32) {
        self.stir(id);
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let along = rb.linvel().dot(dir);
        let need = (speed - along).max(0.0) * rb.mass();
        let j = need.min(THROW_IMPULSE_NS);
        if j > 0.0 {
            rb.apply_impulse(dir * j, true);
        }
    }

    /// Body `b` goes the way it does now, and not as the last step left it.
    pub(crate) fn set_going(&mut self, b: &VoxelBody) {
        self.stir(b.id);
        if let Some(rb) = self.handles.get(&b.id).and_then(|h| self.pw.bodies.get_mut(h.rb)) {
            rb.set_linvel(b.linvel, true);
            rb.set_angvel(b.angvel, true);
        }
    }

    /// A blast at `at` (global cells) throws every body whose centre of mass
    /// is within `reach` cells away from it, at up to `speed` m/s and
    /// [`BLAST_PUSH_NS`] at the centre, falling off linearly to zero at the
    /// reach, with a little spin
    /// from where the push lands on the body.
    pub fn blast(&mut self, at: Vec3, reach: f32, speed: f32) {
        let centre = at * VOXEL_M;
        let reach_m = reach * VOXEL_M;
        let near = |h: &&Handle| self.pw.bodies.get(h.rb).is_some_and(|rb| rb.center_of_mass().distance(centre) < reach_m);
        let near: Vec<u64> = self.handles.iter().filter(|(_, h)| h.bedded.is_some() && near(h)).map(|(&id, _)| id).collect();
        near.into_iter().for_each(|id| self.stir(id));
        for h in self.handles.values() {
            let Some(rb) = self.pw.bodies.get_mut(h.rb) else { continue };
            let com = rb.center_of_mass();
            let off = com - centre;
            let d = off.length();
            if d >= reach_m {
                continue;
            }
            let dir = if d > 1e-4 { off / d } else { Vec3::Y };
            let v = speed * (1.0 - d / reach_m);
            // pushed a little below the centre of mass, so pieces tumble
            let point = com - dir * 0.05 - Vec3::Y * 0.05;
            // a light piece is off at the speed of the blast, a heavy one
            // is shoved by what of the blast meets it
            let push = BLAST_PUSH_NS * (reach_m * 0.5).powi(2) * (1.0 - d / reach_m);
            let j = dir * (v * rb.mass()).min(push);
            rb.apply_impulse_at_point(j, point, true);
        }
    }

    /// How many cells the centre of mass of `b` has to come up to be in the
    /// open, if it sank into solid ground by more than contacts give
    /// ([`SUNK_CELLS`]). (Land that is not there has buried no one, nor does
    /// it end in the open: a ball on a rope beside it went up to the hook at a
    /// stroke.)
    pub(crate) fn sunk(&self, world: &World, b: &VoxelBody) -> Option<f32> {
        if b.sleeping || !self.handles.contains_key(&b.id) {
            return None;
        }
        let solid = |q: IVec3| world.brick(q).map(stops_half);
        let com = b.com_world();
        let q = (com + Vec3::Y * SUNK_CELLS).floor().as_ivec3().div_euclid(IVec3::splat(RES));
        if !self.mirrors(q * RES) || solid(q) != Some(true) {
            return None;
        }
        let up = (1..64).find(|&k| solid(q + IVec3::Y * k) == Some(false))?;
        // (it ends half a pcell into the open)
        Some(((q.y + up) * RES) as f32 + 0.5 * RES as f32 - com.y)
    }

    /// The terrain collider mirrors only the exposed skin, and a thin chip can
    /// slip through it: it would fall out of the world. What sank
    /// (`sunk`) comes up to the first open pcell above and falls from
    /// there. Returns how many did. (To put it to sleep there by hand leaves
    /// it without contacts: the solver goes on moving what shares an island
    /// with something awake, and it fell through the ground over and over.)
    pub fn surface_buried(&mut self, world: &World, bodies: &mut [VoxelBody]) -> u32 {
        let mut lifted = 0;
        for b in bodies.iter_mut() {
            let Some(up) = self.sunk(world, b) else { continue };
            b.pos.y += up;
            b.prev_pos = b.pos;
            b.linvel = Vec3::ZERO;
            b.angvel = Vec3::ZERO;
            let rb = &mut self.pw.bodies[self.handles[&b.id].rb];
            rb.set_position(Pose::from_parts(b.pos * VOXEL_M, b.rot), true);
            rb.set_linvel(Vec3::ZERO, true);
            rb.set_angvel(Vec3::ZERO, true);
            lifted += 1;
        }
        lifted
    }

    /// Is this cell's brick mirrored into the terrain collider?
    pub fn mirrors(&self, p: IVec3) -> bool {
        self.land.holds(p.div_euclid(IVec3::splat(BLOCK)))
    }

    /// Terrain collider occupancy at a cell (tests / debug view).
    pub fn terrain_has(&self, p: IVec3) -> bool {
        self.land.has(p.div_euclid(IVec3::splat(RES)))
    }

    /// Set a body's pose directly (tests: rotate a body in place).
    pub fn teleport(&mut self, b: &VoxelBody) {
        self.stir(b.id);
        if let Some(h) = self.handles.get(&b.id) {
            self.pw.bodies[h.rb].set_position(Pose::from_parts(b.pos * VOXEL_M, b.rot), true);
        }
    }

    /// Everything that lies still wakes up.
    pub(crate) fn rouse(&mut self) {
        for h in self.handles.values() {
            if self.pw.bodies.get(h.rb).is_some_and(|rb| rb.is_sleeping()) {
                self.pw.wake_up(h.rb, true);
            }
        }
    }

    /// Press on a body in its middle for the next step, newtons and newton
    /// metres. It wakes.
    pub(crate) fn press(&mut self, id: u64, force: Vec3, torque: Vec3) {
        self.stir(id);
        if let Some(h) = self.handles.get(&id).filter(|_| force.is_finite() && torque.is_finite()) {
            self.controls.push((h.rb, force, torque));
        }
    }

    pub fn set_gravity(&mut self, g: Vec3) {
        self.pw.gravity = g;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Land that is not loaded counts as solid.
    fn exposed(world: &World, q: IVec3) -> bool {
        let solid = |q| world.brick(q).is_none_or(stops_half);
        solid(q) && [IVec3::X, IVec3::Y, IVec3::Z].iter().any(|&n| !solid(q + n) || !solid(q - n))
    }
    use crate::body::density;
    use crate::material::ids::*;
    use crate::scene::{block, dm, dmf};
    use crate::sim::{Command, Sim};
    use crate::water::LITRE;
    use crate::world::{EditShape, AIR};
    use glam::Quat;
    use std::collections::HashMap;

    /// 9.6×6.4×6.4 m with a stone floor 0.4 m high.
    fn world() -> World {
        let mut w = World::with_chunks(dm(3, 2, 2));
        w.apply_edit(1, EditShape::Box { min: dm(0, 0, 0), max: dm(96, 4, 64) }, STONE);
        w
    }

    fn total(sim: &Sim) -> HashMap<MaterialId, u64> {
        let mut t = sim.world.material_counts();
        for (m, n) in sim.body_material_counts() {
            *t.entry(m).or_insert(0) += n;
        }
        t
    }

    /// A bit of a twig with a great many leaves under it.
    fn tufted() -> VoxelBody {
        let twig = (0..12).map(|i| (IVec3::new(i, 38, 12), BARK_PINE));
        let leaves = (0..38 * 24 * 24).map(|i| IVec3::new(i % 24, i / 576, i / 24 % 24)).filter(|c| (c.x * 7 + c.y * 5 + c.z * 3) % 29 == 0);
        let cells: Vec<_> = twig.chain(leaves.map(|c| (c, LEAVES_PINE))).collect();
        VoxelBody::from_world_cells(0, &cells)
    }

    /// Leaves have no corners to catch with, and a tuft that drops one now and
    /// then is not another thing each time.
    #[test]
    fn a_tuft_collides_as_a_few_balls_and_keeps_them_as_it_sheds() {
        let mut b = tufted();
        b.pos = dmf(40.0, 10.0, 30.0);
        let c = Collider::new(&b);
        let Form::Balls(balls, _) = &c.form else { panic!("it has corners") };
        assert!(!c.fill.structural && balls.len() <= TUFT_BALLS.1);
        for &(at, r) in balls {
            let (lo, hi) = ((at - r) / VOXEL_M, (at + r) / VOXEL_M);
            assert!(lo.cmpgt(Vec3::splat(-3.0)).all() && hi.cmplt(b.dims.as_vec3() + 3.0).all(), "{lo} to {hi} is not where it is");
        }
        let mut sim = Sim::new(world());
        let id = sim.spawn_body(b);
        (0..120).for_each(|_| drop(sim.step()));
        let made = sim.rigid.stats.body_rebuilds;
        let mut shed = |one_in: i32| {
            let b = sim.bodies.iter_mut().find(|b| b.id == id).expect("it is there");
            let had = b.solid;
            b.lose_leaves(|c| (c.x + c.y * 3 + c.z * 5).rem_euclid(one_in) == 0);
            assert!(b.solid < had);
            (0..30).for_each(|_| drop(sim.step()));
            sim.rigid.stats.body_rebuilds - made
        };
        assert_eq!(shed(12), 0, "a twelfth of its leaves made it another thing");
        assert_eq!(shed(2), 1, "it lies on leaves that it has no longer");
    }

    /// A sprig that is mostly leaves lies on them: with contacts for its few
    /// cells of wood alone it sank into the ground, was brought up, and sank
    /// again, for good.
    #[test]
    fn a_tuft_on_a_twig_comes_to_rest_on_its_leaves() {
        for turn in [Quat::IDENTITY, Quat::from_rotation_x(3.0), Quat::from_rotation_z(1.2)] {
            let mut sim = Sim::new(world());
            let mut b = tufted();
            b.pos = dmf(40.0, 10.0, 30.0);
            b.rot = turn;
            let id = sim.spawn_body(b);
            for _ in 0..360 {
                sim.step();
            }
            assert_eq!(sim.counters.bodies_surfaced, 0, "it sank into the ground");
            let b = sim.bodies.iter().find(|b| b.id == id).expect("it is there");
            assert!(b.sleeping, "it never came to rest: {} {}", b.linvel, b.angvel);
        }
    }

    /// What slipped into the ground comes up once and stays there, whatever
    /// else is going on.
    #[test]
    fn what_sank_into_the_ground_comes_up_for_good() {
        let mut sim = Sim::new(world());
        let chip = |at: IVec3| {
            let mut b = VoxelBody::from_world_cells(0, &block(IVec3::new(6, 4, 9), STONE));
            b.pos = at.as_vec3();
            b
        };
        let other = sim.spawn_body(chip(dm(20, 200, 20)));
        let sunk = sim.spawn_body(chip(dm(50, 3, 30)));
        for _ in 0..90 {
            sim.step();
        }
        let of = |id: u64| sim.bodies.iter().find(|b| b.id == id).expect("it is there");
        assert!(!of(other).sleeping, "nothing else is going on any more");
        assert_eq!(sim.counters.bodies_surfaced, 1);
        let b = of(sunk);
        assert!(b.com_world().y > dm(0, 4, 0).y as f32 && b.linvel.length() < 0.05, "{} {}", b.com_world(), b.linvel);
    }

    #[test]
    fn a_simple_piece_collides_as_boxes_that_fit_its_cells() {
        let form = |cells: &mut dyn Iterator<Item = IVec3>| {
            let cells: Vec<_> = cells.map(|c| (c, STONE)).collect();
            let b = VoxelBody::from_world_cells(1, &cells);
            (Collider::new(&b), b)
        };
        let block = |lo: IVec3, hi: IVec3| (lo.z..hi.z).flat_map(move |z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| IVec3::new(x, y, z))));
        let boxes = |c: Collider| match c.form {
            Form::Boxes(b) => b,
            Form::Balls(..) | Form::Grid(..) => panic!("no boxes"),
        };
        // a board thinner than a pcell is as thin as it looks
        let (board, _) = form(&mut block(IVec3::ZERO, IVec3::new(50, 3, 21)));
        assert_eq!(boxes(board), [(IVec3::ZERO, IVec3::new(49, 2, 20))]);
        // an L
        let (l, _) = form(&mut block(IVec3::ZERO, IVec3::new(40, 9, 8)).chain(block(IVec3::new(0, 9, 0), IVec3::new(5, 30, 8))));
        assert!(boxes(l).len() <= 4);
        // a splinter of glass: every cell of it is inside, and its centre
        // of mass has something under it whichever way it lies
        let shard = |c: &IVec3| c.y * 22 < c.x * 23 && c.y * 3 > c.x - 14;
        let (splinter, body) = form(&mut block(IVec3::ZERO, IVec3::new(22, 23, 4)).filter(shard));
        let b = boxes(splinter);
        assert!(body.solid_cells().all(|(c, _)| b.iter().any(|&(lo, hi)| c.cmpge(lo).all() && c.cmple(hi).all())));
        // a checkerboard of pcells, and something large
        let (checker, _) = form(&mut block(IVec3::ZERO, IVec3::splat(4 * RES)).filter(|c| (*c / RES).element_sum() % 2 == 0));
        assert!(matches!(checker.form, Form::Grid(..)));
        let (large, _) = form(&mut block(IVec3::ZERO, IVec3::splat(5 * RES)));
        assert!(matches!(large.form, Form::Grid(..)));
    }

    /// A slack cord cannot slow a free pair. Once it carries tension,
    /// bending dissipates energy without a net force or a net torque.
    #[test]
    fn rope_resistance_preserves_the_momenta_of_a_free_pair() {
        let mut sim = Sim::new(world());
        let ids = [20, 40].map(|x| {
            let cells = block(dm(1, 2, 1), STONE).into_iter().map(|(c, m)| (c + dm(x, 25, 15), m)).collect::<Vec<_>>();
            sim.spawn_body(VoxelBody::from_world_cells(0, &cells))
        });
        let [a, b] = [0, 1].map(|i| sim.bodies[i].com_world());
        sim.submit(Command::Join { kind: crate::joint::JointKind::Rope as u8, a, b, length: 0., axis: Vec3::Y, strength: 0. });
        sim.step();
        let mut cord = sim.joints[0];
        let p = &mut sim.rigid;
        let ends = ids.map(|id| {
            let handle = p.handles[&id].rb;
            let body = sim.bodies.iter().find(|b| b.id == id).unwrap();
            (handle, body.mass.com * VOXEL_M)
        });
        p.pw.bodies[ends[1].0].set_linvel(Vec3::new(0., 1.2, 0.6), true);
        let state = |p: &Physics| {
            let (mut linear, mut angular, mut energy) = (Vec3::ZERO, Vec3::ZERO, 0.);
            for &(h, _) in &ends {
                let rb = &p.pw.bodies[h];
                let mv = rb.linvel() * rb.mass();
                let spin = rb.mass_properties().effective_angular_inertia() * rb.angvel();
                linear += mv;
                angular += rb.center_of_mass().cross(mv) + spin;
                energy += 0.5 * (mv.dot(rb.linvel()) + spin.dot(rb.angvel()));
            }
            (linear, angular, energy)
        };
        let before = state(p);
        cord.load = 100.;
        cord.length += 2.;
        p.rope_friction(ends, &cord);
        assert_eq!(before, state(p));
        cord.length -= 2.;
        p.rope_friction(ends, &cord);
        let after = state(p);
        assert!(after.2 < before.2);
        assert!(after.0.distance(before.0) < 1e-5);
        assert!(after.1.distance(before.1) < 1e-5);
    }

    /// The same share of its weight wakes a stone and a trunk, as a push
    /// and, by how far out their mass is, as a turn. However it lies.
    #[test]
    fn a_ripple_wakes_no_trunk() {
        let bar = |x: i32, y: i32, z: i32| {
            let cells: Vec<_> = (0..x).flat_map(|i| (0..y).flat_map(move |j| (0..z).map(move |k| (IVec3::new(i, j, k), LOG)))).collect();
            VoxelBody::from_world_cells(0, &cells)
        };
        let (mut trunk, stone) = (bar(480, 24, 24), bar(24, 24, 24));
        let rest = WaterForce { force: Vec3::new(-400.0, 900.0, 30.0), torque: Vec3::new(5.0, -60.0, 8.0), ..Default::default() };
        let wakes = |b: &VoxelBody, push: Vec3, turn: Vec3, jointed: bool| {
            let now = WaterForce { force: rest.force + push, torque: rest.torque + turn, ..rest };
            now.stirs(&rest, b, jointed)
        };
        for b in [&trunk, &stone] {
            let weight = b.mass.mass_kg * GRAVITY_MS2;
            for way in [Vec3::X, Vec3::Y, Vec3::Z] {
                assert!(!wakes(b, way * 0.019 * weight, Vec3::ZERO, false) && wakes(b, way * 0.021 * weight, Vec3::ZERO, false));
            }
        }
        // a ripple of 10 N under one end: nothing to 500 kg, much to 30
        let weight = trunk.mass.mass_kg * GRAVITY_MS2;
        assert!(weight > 3000.0, "{weight} N");
        let ripple = |b: &VoxelBody, side: Vec3| {
            let out = b.rot * (Vec3::X * b.solid as f32 / (24.0 * 24.0) * 0.5 * VOXEL_M);
            wakes(b, b.rot * side * 10.0, out.cross(b.rot * side * 10.0), false)
        };
        for rot in [glam::Quat::IDENTITY, glam::Quat::from_euler(glam::EulerRot::XYZ, 0.4, 1.1, -0.7)] {
            trunk.rot = rot;
            assert!(!ripple(&trunk, Vec3::Y) && !ripple(&trunk, Vec3::Z));
            // along itself it turns as easily as something as thin
            let twist = rot * Vec3::X * 0.02 * weight * 0.2;
            assert!(wakes(&trunk, Vec3::ZERO, twist, false), "{rot}");
            assert!(!wakes(&trunk, Vec3::ZERO, rot * Vec3::Y * twist.length(), false), "{rot}");
            // a real change of the current turns it
            assert!(wakes(&trunk, Vec3::ZERO, rot * Vec3::Y * 0.05 * weight * 3.0, false));
        }
        assert!(ripple(&stone, Vec3::Y));
        // on an axle nothing holds it
        assert!(wakes(&trunk, Vec3::ZERO, Vec3::Y * 0.0021 * weight, true));
    }

    /// Rubble collides as a few boxes: it lands, piles up and sleeps on the
    /// ground, and a ray finds every part of an L.
    #[test]
    fn rubble_of_boxes_piles_up_and_comes_to_rest() {
        let mut w = World::with_chunks(dm(2, 2, 2));
        w.fill_box(IVec3::ZERO, dm(64, 4, 64), STONE);
        let mut sim = Sim::new(w);
        let r = RES as f32;
        for i in 0..60 {
            let at = dm(20 + (i % 5) * 3, 8 + (i / 25) * 4, 20 + ((i / 5) % 5) * 3);
            let mut cells = block(dm(2, 1, 1), PLANKS);
            if i % 2 == 0 {
                cells.extend(block(dm(1, 1, 1), PLANKS).iter().map(|c| (c.0 + IVec3::Y * RES, c.1)));
            }
            cells.iter_mut().for_each(|c| c.0 += at);
            sim.spawn_body(VoxelBody::from_world_cells(0, &cells));
        }
        sim.step();
        let h = &sim.rigid.handles[&1];
        assert_eq!(sim.rigid.pw.bodies[h.rb].colliders().len(), 2);
        // the upright cell of the first L, from above
        let t = sim.rigid.cast_ray_body(1, sim.bodies[0].pos + dmf(0.5, 6.0, 0.5), -Vec3::Y, 20.0 * r).expect("hit");
        assert!((t / r - 4.0).abs() < 0.2, "{t}");
        for _ in 0..600 {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 60);
        assert!(sim.bodies.iter().all(|b| b.sleeping), "{} awake", sim.bodies.iter().filter(|b| !b.sleeping).count());
        assert!(sim.bodies.iter().all(|b| b.com_world().y > 4.0 * r && b.com_world().y < 12.0 * r));
    }

    /// Cutting both posts drops the deck as one rigid body; it lands on the floor,
    /// comes to rest and every material balances exactly.
    #[test]
    fn cut_deck_falls_rests_and_balances() {
        let mut sim = Sim::new(world());
        let edits = [
            (EditShape::Box { min: dm(10, 4, 10), max: dm(12, 20, 12) }, LOG),
            (EditShape::Box { min: dm(40, 4, 10), max: dm(42, 20, 12) }, LOG),
            (EditShape::Box { min: dm(8, 20, 8), max: dm(44, 22, 14) }, PLANKS),
        ];
        for (i, (shape, material)) in edits.into_iter().enumerate() {
            sim.submit(Command::Edit { op_id: 10 + i as u64, shape, material });
        }
        sim.step();
        let before = total(&sim);
        // cut at floor level: no stubs remain, the deck lands on the floor
        let cut = |x| EditShape::Box { min: dm(x, 4, 10), max: dm(x + 2, 5, 12) };
        sim.submit(Command::Edit { op_id: 20, shape: cut(10), material: AIR });
        sim.step();
        assert!(sim.bodies.is_empty(), "one post still holds the deck");
        sim.submit(Command::Edit { op_id: 21, shape: cut(40), material: AIR });
        // found in the cut's tick, out of the world a few ticks later (a
        // big part: see sim::PUBLISH_DELAY)
        for _ in 0..4 + crate::sim::PUBLISH_DELAY {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 1, "deck + post stubs = one body");
        let mut dug = HashMap::new();
        dug.insert(LOG, 8 * dm(1, 1, 1).element_product() as u64);
        for _ in 0..600 {
            sim.step();
            assert!(sim.rigid.terrain_in_sync(&sim.world));
        }
        let b = &sim.bodies[0];
        assert!(b.sleeping, "body should come to rest (v = {})", b.linvel);
        // lowest point of the body sits on the floor top (0.4 m), within a few mm
        let low = b
            .solid_cells()
            .map(|(c, _)| {
                (0..8).map(|i| b.to_world(c.as_vec3() + Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32)).y).fold(f32::MAX, f32::min)
            })
            .fold(f32::MAX, f32::min);
        assert!((low - 4.0 * RES as f32).abs() < 0.4, "resting height {low}");
        let after = total(&sim);
        for (m, n) in &before {
            assert_eq!(after.get(m).copied().unwrap_or(0) + dug.get(m).copied().unwrap_or(0), *n, "material {m}");
        }
        assert!(sim.rigid.stats.terrain_voxels > 0);
    }

    /// An asymmetric body turned 90° about each axis — the collider
    /// boundary seen by Rapier rays and the drawn cells (CPU mirror of the GPU
    /// body DDA) differ by far less than one cell.
    #[test]
    fn rotated_collider_matches_drawn_cells() {
        let w = World::new();
        let mut cells = vec![];
        for size in [dm(7, 1, 1), dm(1, 5, 1), dm(1, 1, 3)] {
            cells.extend(block(size, crate::material::ids::BRICK));
        }
        let mut ph = Physics::new();
        ph.set_gravity(Vec3::ZERO);
        let mut b = crate::body::VoxelBody::from_local(1, dm(7, 5, 3), &cells, dmf(50.0, 50.0, 50.0), Quat::IDENTITY);
        ph.sync(&w, &[], std::slice::from_ref(&b));
        let mut rng = crate::rng::Rng::new(3);
        let mut worst = 0.0f32;
        let mut compared = 0;
        for rot in [
            Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Quat::from_euler(glam::EulerRot::XYZ, 0.4, 1.1, -0.7),
        ] {
            b.rot = rot;
            ph.teleport(&b);
            let centre = b.to_world(dmf(3.5, 2.5, 1.5));
            for _ in 0..400 {
                let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5).normalize();
                let o = centre - d * 30.0 * RES as f32 + dmf(rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5) * 6.0;
                let drawn = b.raycast(o, d, 800.0).map(|h| h.t);
                let coll = ph.cast_ray_body(1, o, d, 800.0);
                match (drawn, coll) {
                    (Some(a), Some(c)) => {
                        worst = worst.max((a - c).abs());
                        compared += 1;
                    }
                    (None, None) => {}
                    (a, c) => panic!("drawn {a:?} vs collider {c:?} for o={o} d={d}"),
                }
            }
        }
        eprintln!("collider vs drawn: {compared} ray pairs, max drawn-vs-collider deviation {worst:.5} cells");
        assert!(compared > 200, "{compared}");
        assert!(worst <= 0.01, "max deviation {worst} cells (expected exact agreement)");
    }

    /// The land is one collider to the solver, but what changes at one end
    /// of it is no news at the other: neither an edit there nor a body that
    /// rolls over land no one has been on wakes a pile that lies still.
    #[test]
    fn what_changes_far_away_wakes_no_one() {
        let mut w = World::with_chunks(dm(6, 2, 2));
        w.fill_box(IVec3::ZERO, dm(192, 4, 64), STONE);
        let mut sim = Sim::new(w);
        let crate_at = |x: i32, y: i32| {
            let cells: Vec<_> = block(dm(4, 4, 4), PLANKS).iter().map(|c| (c.0 + dm(x, y, 30), c.1)).collect();
            VoxelBody::from_world_cells(0, &cells)
        };
        let pile = [sim.spawn_body(crate_at(10, 4)), sim.spawn_body(crate_at(10, 8))];
        let far = sim.spawn_body(crate_at(100, 4));
        for _ in 0..240 {
            sim.step();
        }
        assert!(sim.bodies.iter().all(|b| b.sleeping), "everything has come to rest");
        let blocks = sim.rigid.stats.bricks_mirrored;
        let asleep = |sim: &Sim, id: u64| sim.bodies.iter().find(|b| b.id == id).unwrap().sleeping;
        // dug from under the far one, which rolls off along the land
        let hole = EditShape::Box { min: dm(98, 1, 28), max: dm(102, 4, 36) };
        sim.submit(Command::Edit { op_id: 1, shape: hole, material: AIR });
        sim.step();
        assert!(!asleep(&sim, far), "the hole is under this one");
        let pushed = sim.bodies.iter().position(|b| b.id == far).unwrap();
        sim.bodies[pushed].revision += 1;
        sim.bodies[pushed].linvel = Vec3::new(8.0, 3.0, 0.0);
        for t in 0..240 {
            sim.step();
            assert!(pile.iter().all(|&id| asleep(&sim, id)), "tick {t}: the pile was woken");
        }
        assert!(sim.rigid.stats.bricks_mirrored > blocks, "it came to new land");
        // and from under the pile
        sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: dm(8, 1, 28), max: dm(16, 4, 36) }, material: AIR });
        let high = sim.bodies.iter().find(|b| b.id == pile[1]).unwrap().pos.y;
        for _ in 0..60 {
            sim.step();
        }
        let now = sim.bodies.iter().find(|b| b.id == pile[1]).unwrap().pos.y;
        assert!(now < high - 2.0 * RES as f32, "the pile fell into the hole: {high} to {now}");
    }

    /// 100 small edits right next to a resting body — after every
    /// physics step the terrain collider reflects the accepted revision.
    #[test]
    fn collider_tracks_edits() {
        let mut sim = Sim::new(world());
        let cells: Vec<(IVec3, MaterialId)> = block(dm(6, 1, 6), PLANKS);
        sim.spawn_body(crate::body::VoxelBody::from_local(0, dm(6, 1, 6), &cells, dmf(40.0, 4.0, 30.0), Quat::IDENTITY));
        let mut rng = crate::rng::Rng::new(9);
        let mut checked = 0;
        for i in 0..100 {
            let p = dm(rng.range_i32(30, 56), rng.range_i32(1, 6), rng.range_i32(20, 46));
            let material = if i % 3 == 0 { STONE } else { AIR };
            sim.submit(Command::Edit { op_id: 100 + i, shape: EditShape::Box { min: p, max: p + IVec3::splat(RES) }, material });
            sim.step();
            assert!(sim.rigid.terrain_in_sync(&sim.world), "edit {i}");
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let q = p / RES + IVec3::new(dx, dy, dz);
                        if sim.rigid.mirrors(q * RES) {
                            assert_eq!(sim.rigid.terrain_has(q * RES), exposed(&sim.world, q), "edit {i} cell {q}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 300, "only {checked} cells were inside mirrored bricks");
    }

    /// A spinning body without contacts is dug in two; total linear
    /// momentum after the split matches the remaining material's momentum (≤ 1 %).
    #[test]
    fn split_transfers_momentum() {
        let mut sim = Sim::new(world());
        sim.rigid.set_gravity(Vec3::ZERO);
        let cells: Vec<(IVec3, MaterialId)> = block(dm(24, 1, 1), PLANKS).iter().map(|c| (c.0, if c.0.x < 12 * RES { PLANKS } else { STONE })).collect();
        let mut b = crate::body::VoxelBody::from_local(0, dm(24, 1, 1), &cells, dmf(30.0, 40.0, 30.0), Quat::IDENTITY);
        b.linvel = Vec3::new(0.5, 0.2, 0.0);
        b.angvel = Vec3::new(0.0, 0.0, 2.0);
        sim.spawn_body(b);
        for _ in 0..10 {
            sim.step();
        }
        let body = sim.bodies[0].clone();
        let motion = body.motion();
        // the dig cuts the bar 1.5 m along, wherever it is now
        let cut = EditShape::Sphere { center: body.to_world(dmf(15.5, 0.5, 0.5)).floor().as_ivec3(), radius: 1.5 * RES as f32 };
        let p_ref: Vec3 = body
            .solid_cells()
            .filter(|(c, _)| !cut.contains(body.to_world(c.as_vec3() + Vec3::splat(0.5)).floor().as_ivec3()))
            .map(|(c, m)| motion.at(body.to_world(c.as_vec3() + Vec3::splat(0.5))) * density(m) * VOXEL_M.powi(3))
            .sum();
        sim.submit(Command::Edit { op_id: 50, shape: cut, material: AIR });
        sim.step();
        assert_eq!(sim.bodies.len(), 2, "dig splits the bar");
        assert_eq!(sim.counters.body_splits, 1);
        let p: Vec3 = sim.bodies.iter().map(|q| q.linvel * q.mass.mass_kg).sum();
        let err = (p - p_ref).length() / p_ref.length();
        assert!(err <= 0.01, "momentum {p} vs {p_ref} ({:.3} %)", err * 100.0);
    }

    /// What is long and is cut at both of its ends in one tick keeps its
    /// collider, less what is gone, and that is the one it would get anew.
    #[test]
    fn a_body_cut_at_both_ends_keeps_its_collider() {
        let mut sim = Sim::new(world());
        let size = dm(60, 3, 3);
        sim.spawn_body(VoxelBody::from_local(0, size, &block(size, STONE), dmf(18.0, 4.0, 30.0), Quat::IDENTITY));
        for _ in 0..5 {
            sim.step();
        }
        let grid = |sim: &Sim| -> Vec<IVec3> {
            let b = &sim.bodies[0];
            let collider = sim.rigid.pw.bodies[sim.rigid.handles[&b.id].rb].colliders()[0];
            let shape = sim.rigid.pw.colliders[collider].shape();
            let cells = &shape.as_shape::<cells::Grid>().expect("too large for boxes").0;
            (0..60 * 9).map(|i| IVec3::new(i % 60, i / 60 % 3, i / 180)).filter(|q| cells.has(*q)).collect()
        };
        assert_eq!(grid(&sim).len(), 60 * 9);
        let (rebuilt, body) = (sim.rigid.stats.body_rebuilds, sim.bodies[0].clone());
        for (k, x) in [0.5, 59.5].into_iter().enumerate() {
            let center = body.to_world(dmf(x, 2.5, 1.5)).floor().as_ivec3();
            sim.submit(Command::Edit { op_id: 60 + k as u64, shape: EditShape::Sphere { center, radius: 1.4 * RES as f32 }, material: AIR });
        }
        sim.step();
        assert_eq!((sim.bodies.len(), sim.rigid.stats.body_rebuilds), (1, rebuilt), "it is one still, and nothing was built again");
        let Form::Grid(_, mut anew) = Collider::new(&sim.bodies[0]).form else { panic!("too large for boxes") };
        anew.sort_unstable_by_key(|q| (q.z, q.y, q.x));
        let now = grid(&sim);
        assert!(now.len() < 60 * 9 - 4 && now.iter().any(|q| q.x == 0) && now.iter().any(|q| q.x == 59), "{}", now.len());
        assert_eq!(now, anew);
    }

    /// Stone block of `n` chunks with air rooms (cells); water is added by the caller.
    fn rock(n: IVec3, rooms: &[(IVec3, IVec3)]) -> World {
        let mut w = World::with_chunks(n);
        w.apply_edit(1 << 40, EditShape::Box { min: IVec3::ZERO, max: n * 32 }, STONE);
        for (i, &(min, max)) in rooms.iter().enumerate() {
            w.apply_edit((1 << 40) + 1 + i as u64, EditShape::Box { min, max }, AIR);
        }
        w
    }

    /// The walking player is stopped by a body lying on the floor and can
    /// stand on top of it.
    #[test]
    fn player_blocked_by_and_stands_on_body() {
        let r = RES as f32;
        let mut sim = Sim::new(world());
        sim.spawn_body(board(0, dm(20, 10, 20), dmf(40.0, 4.5, 20.0)));
        for _ in 0..90 {
            sim.step();
        }
        let (lo, hi) = sim.bodies[0].world_aabb();
        assert!((lo.y / r - 4.0).abs() < 0.05, "board rests on the floor, bottom at {}", lo.y);
        let dt = 1.0 / 60.0;
        // walk into its side
        let mut pl = crate::player::Player::new(dmf(20.0, 4.0, 30.0));
        for _ in 0..120 {
            sim.player_step(&mut pl, dmf(40.0, 0.0, 0.0), false, dt);
            sim.step();
        }
        let reach = pl.pos.x + crate::player::HALF_W;
        println!("player stopped with its front at x {reach:.2}, board side at {:.2}", lo.x);
        assert!(reach <= lo.x + 0.3 * r && reach > lo.x - 1.5 * r, "front {reach}, board {}", lo.x);
        // drop onto its top
        let mut pl = crate::player::Player::new(dmf(50.0, 30.0, 30.0));
        for _ in 0..120 {
            sim.player_step(&mut pl, Vec3::ZERO, false, dt);
            sim.step();
        }
        println!("player feet at y {:.2}, board top at {:.2}", pl.pos.y, hi.y);
        assert!(pl.on_ground && (pl.pos.y - hi.y).abs() < 0.5 * r, "feet {} top {}", pl.pos.y, hi.y);
    }

    /// Walking into a loose board shoves it along; a much heavier block only
    /// creeps, since a push is capped at PUSH_FORCE_N.
    #[test]
    fn player_pushes_a_body() {
        let dt = 1.0 / 60.0;
        let shove = |d: IVec3| {
            let mut sim = Sim::new(world());
            sim.spawn_body(board(0, d, dmf(40.0, 4.5, 20.0)));
            for _ in 0..90 {
                sim.step();
            }
            let x0 = sim.bodies[0].world_aabb().0.x;
            let mut pl = crate::player::Player::new(dmf(30.0, 4.0, 20.0) + Vec3::Z * d.z as f32 * 0.5);
            let wish = dmf(40.0, 0.0, 0.0);
            let mut pushes = 0;
            for _ in 0..120 {
                sim.player_step(&mut pl, wish, false, dt);
                if let Some(p) = sim.push_contact(&pl, wish) {
                    sim.submit(p);
                    pushes += 1;
                }
                sim.step();
            }
            ((sim.bodies[0].world_aabb().0.x - x0) / RES as f32, pushes)
        };
        let (light, n) = shove(dm(6, 4, 6));
        let (heavy, m) = shove(dm(16, 16, 16));
        println!("light board moved {light:.1} dm after {n} pushes, heavy block {heavy:.1} after {m}");
        assert!(n > 0 && m > 0, "the player touched both");
        assert!(light > 4.0, "the board slid along: {light}");
        assert!(heavy < light * 0.25, "heavy {heavy} vs light {light}");
    }

    /// A held light board rises to the hand and stays there, calm; a heavy
    /// block is only dragged along the ground; a throw sends the board off
    /// fast along the view.
    #[test]
    fn hold_and_throw() {
        let carry = |d: IVec3| {
            let mut sim = Sim::new(world());
            let id = sim.spawn_body(board(0, d, dmf(40.0, 4.5, 20.0)));
            for _ in 0..60 {
                sim.step();
            }
            let start = sim.bodies[0].com_world();
            let target = start + dmf(6.0, 15.0, 0.0);
            for _ in 0..120 {
                sim.submit(Command::Hold { body: id, target });
                sim.step();
            }
            (sim, id, start, target)
        };
        let (mut sim, id, _, target) = carry(dm(4, 2, 4));
        let b = &sim.bodies[0];
        println!("light: {:.1} kg, {:.2} cells from the hand, {:.2} m/s", b.mass.mass_kg, b.com_world().distance(target), b.linvel.length());
        assert!(b.com_world().distance(target) < 1.5 * RES as f32, "held at the hand: {} vs {target}", b.com_world());
        assert!(b.linvel.length() < 0.5 && b.angvel.length() < 1.0, "held calmly: {} {}", b.linvel, b.angvel);
        let dir = Vec3::new(0.6, 0.0, 0.8);
        sim.submit(Command::Throw { body: id, dir, speed: 12.0 });
        sim.step();
        let v = sim.bodies[0].linvel.dot(dir);
        assert!(v > 5.5, "thrown: {v} m/s");
        let (sim, _, start, _) = carry(dm(16, 16, 16));
        let b = &sim.bodies[0];
        println!("heavy: {:.0} kg, rose {:.2} cells", b.mass.mass_kg, b.com_world().y - start.y);
        assert!(b.mass.mass_kg > HOLD_MAX_KG && b.com_world().y - start.y < RES as f32, "too heavy to lift: {}", b.com_world() - start);
    }

    /// A plank board (dims in cells) at `pos`.
    fn board(id: u64, d: IVec3, pos: Vec3) -> VoxelBody {
        VoxelBody::from_local(id, d, &block(d, PLANKS), pos, Quat::IDENTITY)
    }

    /// A 600 kg/m³ board in a deep still pool settles with ~60 % of
    /// its volume under water (±10 points), both by the force balance and by
    /// where its bottom ends up relative to the surface.
    #[test]
    fn archimedes_board_floats_at_sixty_percent() {
        let room = (dm(16, 8, 16), dm(80, 60, 80));
        let mut w = rock(dm(3, 2, 3), &[room]);
        let surface = 40 * RES;
        w.apply_edit(1 << 41, EditShape::Box { min: room.0, max: IVec3::new(80 * RES, surface, 80 * RES) }, WATER);
        let mut sim = Sim::new(w);
        let d = dm(8, 3, 8);
        sim.spawn_body(board(0, d, dmf(44.0, 43.0, 44.0)));
        let (mut ticks, mut asleep_since) = (0, None);
        for _ in 0..3600 {
            sim.step();
            ticks += 1;
            match (sim.bodies[0].sleeping, asleep_since) {
                (true, None) => asleep_since = Some(ticks),
                (false, _) => asleep_since = None,
                _ => {}
            }
            // asleep for a full second: settled for good
            if asleep_since.is_some_and(|t| ticks - t >= 60) {
                break;
            }
        }
        let b = &sim.bodies[0];
        let f = sim.water_forces[0];
        let (lo, _) = b.world_aabb();
        let geometric = (surface as f32 - lo.y) / d.y as f32;
        eprintln!(
            "floating board: after {ticks} ticks sleeping {} | force-balance fraction {:.3} | geometric {:.3} | tilt {:.1} deg",
            b.sleeping,
            f.fraction,
            geometric,
            (b.rot * Vec3::Y).angle_between(Vec3::Y).to_degrees()
        );
        assert!((f.fraction - 0.6).abs() <= 0.10, "submerged fraction {}", f.fraction);
        assert!((geometric - 0.6).abs() <= 0.10, "geometric fraction {geometric}");
        assert!(b.linvel.length() < 0.05, "settled, speed {}", b.linvel.length());
    }

    /// Channel 8 m long with a 0.6 m deep still layer; optionally a column of
    /// water is poured in at the left end (a surge travelling in +x).
    fn channel(surge: bool, with_body: bool) -> Sim {
        let room = (dm(4, 8, 40), dm(92, 48, 56));
        let mut w = rock(dm(3, 2, 3), &[room]);
        w.apply_edit(1 << 41, EditShape::Box { min: room.0, max: dm(92, 14, 56) }, WATER);
        let mut sim = Sim::new(w);
        if with_body {
            sim.spawn_body(board(0, dm(6, 2, 6), dmf(36.0, 13.0, 45.0)));
        }
        if surge {
            sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: dm(4, 14, 40), max: dm(20, 40, 56) }, material: WATER });
        }
        sim
    }

    #[test]
    fn paddling_moves_a_wet_board_and_the_brake_stops_it() {
        let mut sim = channel(false, true);
        for _ in 0..90 {
            sim.step();
        }
        let id = sim.bodies[0].id;
        let x = sim.bodies[0].pos.x;
        let water = sim.water.all_units(&sim.world);
        for i in 0..55 {
            sim.submit(Command::Row { body: id, throttle: 95, turn: if i > 39 { 70 } else { 0 }, brake: false });
            sim.step();
        }
        let boat = &sim.bodies[0];
        assert!(boat.pos.x > x + 8.0 * RES as f32, "moved {} cells", boat.pos.x - x);
        assert!(boat.bow().z > 0.01, "right turn {:?}", boat.bow());
        let speed = boat.linvel.x;
        for _ in 0..24 {
            sim.submit(Command::Row { body: id, throttle: 100, turn: 0, brake: true });
            sim.step();
        }
        assert!(sim.bodies[0].linvel.x.abs() < speed * 0.25);
        assert_eq!(water, sim.water.all_units(&sim.world));
        assert!(sim.water.balanced());
    }

    #[test]
    fn dry_paddles_and_slack_lines_apply_no_force() {
        let mut sim = Sim::new(World::with_chunks(dm(2, 2, 2)));
        let id = sim.spawn_body(board(0, dm(8, 2, 4), dmf(24.0, 24.0, 24.0)));
        for _ in 0..5 {
            sim.submit(Command::Row { body: id, throttle: 100, turn: 100, brake: false });
            sim.submit(Command::Tow { body: id, hand: dmf(28.0, 28.0, 28.0), length_m: 2.0 });
            sim.step();
        }
        assert_eq!(sim.bodies[0].linvel.x, 0.0);
        assert_eq!(sim.bodies[0].angvel.y, 0.0);
        sim.submit(Command::Tow { body: id, hand: dmf(2.0, 24.0, 25.0), length_m: 0.6 });
        sim.step();
        assert!(sim.bodies[0].linvel.x < -0.05);
    }

    /// Still water pushes a board nowhere (its own ripples come back from the
    /// walls, but add up to nothing); with a current the first noticeable
    /// horizontal force points along the flow (+x).
    #[test]
    fn current_pushes_along_the_flow() {
        let weight = 6.0 * 2.0 * 6.0 * 0.001 * 600.0 * 9.81;
        let mut still = channel(false, true);
        let mut sum = Vec3::ZERO;
        for _ in 0..300 {
            still.step();
            sum += still.water_forces[0].force;
        }
        let mean = sum.x.hypot(sum.z) / 300.0;
        eprintln!("still water: mean horizontal force {mean:.4} N (weight {weight:.1} N)");
        assert!(mean < 1e-3 * weight, "still water pushes sideways: {mean} N");

        let mut flow = channel(true, true);
        let mut first = None;
        for t in 0..600 {
            flow.step();
            let f = flow.water_forces[0].force;
            if f.x.hypot(f.z) > 0.01 * weight {
                first = Some((t, f));
                break;
            }
        }
        let (t, f) = first.expect("the surge should reach the board");
        eprintln!("flowing water: first horizontal force at tick {t}: {f:?}");
        assert!(f.x > 0.0 && f.z.abs() < f.x, "force should point along +x: {f:?}");
    }

    /// A board dropped into still water throws water out of the surface:
    /// the cells lose what is in the air, all of it comes back down, and the
    /// volume adds up at every tick. (It used to start out of the dent it
    /// left, and most of it fell into the water beside that at once.)
    #[test]
    fn splash_takes_water_out_and_puts_it_back() {
        let room = (dm(4, 8, 40), dm(92, 48, 56));
        let mut w = rock(dm(3, 2, 3), &[room]);
        w.apply_edit(1 << 41, EditShape::Box { min: room.0, max: dm(92, 14, 56) }, WATER);
        let mut sim = Sim::new(w);
        sim.spawn_body(board(0, dm(6, 2, 6), dmf(36.0, 40.0, 45.0)));
        let total = sim.water.all_units(&sim.world);
        let mut most = 0;
        for _ in 0..240 {
            sim.step();
            assert!(sim.water.balanced(), "balance at tick {}", sim.tick);
            assert_eq!(sim.water.all_units(&sim.world), total, "tick {}", sim.tick);
            most = most.max(sim.water.airborne());
        }
        let litres = most as f32 / LITRE as f32;
        eprintln!("splash: at most {litres:.1} L in the air");
        assert!(litres > 3.0, "a 2.6 m drop should throw water: {litres} L");
        assert_eq!(sim.water.airborne(), 0, "all of it has landed");
    }

    /// Ticks in which the surge runs down the channel, before it comes back
    /// from the far end.
    const SURGE: usize = 135;

    /// Water held in the channel past `x0` (dm), litres.
    fn water_past(sim: &Sim, x0: i32) -> f32 {
        sim.water.units_in(&sim.world, dm(x0, 8, 40), dm(92, 48, 56)) as f32 / LITRE as f32
    }

    /// A heavy block across the channel: the surge backs up behind it and
    /// the step in the level leans on it. A part of each face it fills stays
    /// open (see `water::couple::MOST_SHUT`), so some of it gets past.
    #[test]
    fn a_block_across_the_channel_holds_the_surge_back_and_is_leant_on() {
        let run = |shut: bool| {
            let mut sim = channel(true, false);
            if shut {
                let size = dm(4, 20, 16);
                sim.spawn_body(VoxelBody::from_local(0, size, &block(size, STONE), dmf(48.0, 8.0, 40.0), Quat::IDENTITY));
            }
            let still = water_past(&sim, 52);
            let mut push = 0f32;
            for _ in 0..SURGE {
                sim.step();
                push = push.max(sim.water_forces.first().map_or(0.0, |f| f.force.x));
            }
            assert!(sim.water.balanced());
            (push, water_past(&sim, 52) - still)
        };
        let ((_, open), (push, shut)) = (run(false), run(true));
        eprintln!("litres of the surge past the block: open {open}, shut {shut}, push {push} N");
        assert!(shut < 0.8 * open, "less water got past: {shut} of {open} L");
        assert!(push > 150.0, "the held water leans on it: {push} N");
    }

    /// A paddle wheel on an axle across the channel: the surge under it
    /// turns it the way the water runs.
    #[test]
    fn a_wheel_on_an_axle_turns_in_the_stream() {
        let mut sim = channel(true, false);
        let size = dm(17, 17, 12);
        let mut cells = block(size, PLANKS);
        cells.retain(|c| [c.0.x, c.0.y].iter().any(|&v| (7 * RES..10 * RES).contains(&v)));
        // axle 1.2 m over the still water, over the surge too, a cell from
        // the wall at z = 39
        sim.spawn_body(VoxelBody::from_local(0, dm(17, 17, 12), &cells, dmf(52.0, 18.0, 41.0), Quat::IDENTITY));
        sim.submit(Command::Join {
            kind: crate::joint::JointKind::Hinge as u8,
            a: dmf(60.5, 26.5, 39.5),
            b: dmf(60.5, 26.5, 41.5),
            length: 0.0,
            axis: Vec3::Z,
            strength: 0.0,
        });
        let (mut turned, mut last) = (0f32, 0f32);
        for _ in 0..SURGE {
            sim.step();
            let arm = sim.bodies[0].rot * Vec3::X;
            let angle = arm.y.atan2(arm.x);
            let mut d = angle - last;
            d -= (d / std::f32::consts::TAU).round() * std::f32::consts::TAU;
            turned += d;
            last = angle;
        }
        assert_eq!(sim.joints.len(), 1, "the axle holds");
        let hub = sim.bodies[0].to_world(dmf(8.5, 8.5, 0.5));
        eprintln!("wheel in the stream: turned {:.0} degrees, hub at {hub}", turned.to_degrees());
        assert!(hub.distance(dmf(60.5, 26.5, 41.5)) < 1.5 * RES as f32, "on its axle: {hub}");
        assert!(turned > std::f32::consts::FRAC_PI_6, "turned with the water: {} degrees", turned.to_degrees());
    }

    /// A block that slides down a wall onto a ledge as wide as a hand meets
    /// it with all it has: the wall touches it in far more places, but what
    /// stops it is the ledge.
    #[test]
    fn a_ledge_takes_the_blow_of_what_slides_down_a_wall() {
        let mut world = World::with_chunks(IVec3::splat(2) * RES);
        world.fill_box(IVec3::ZERO, dm(20, 60, 60), STONE);
        world.fill_box(dm(22, 0, 26), dm(23, 20, 34), STONE);
        let mut sim = Sim::new(world);
        let size = dm(5, 8, 8);
        let mut b = VoxelBody::from_local(0, size, &block(size, STONE), dmf(20.05, 21.0, 26.0), Quat::IDENTITY);
        b.linvel = Vec3::new(-2.0, -9.0, 0.0);
        sim.spawn_body(b);
        let had = 0.5 * sim.bodies[0].mass.mass_kg * 85.0;
        let mut blows = vec![];
        for _ in 0..12 {
            sim.step();
            blows.extend(sim.blows.iter().map(|b| b.energy));
        }
        let most = blows.iter().copied().fold(0.0, f32::max);
        eprintln!("{most} J of {had} J: {blows:?}");
        assert!(most > 0.9 * had, "{most} J of {had} J");
    }

    /// The current carries a player standing in it; still water does not.
    #[test]
    fn the_current_carries_a_player_and_still_water_does_not() {
        let dt = 1.0 / 60.0;
        let run = |surge: bool| {
            let mut sim = channel(surge, false);
            let mut pl = crate::player::Player::new(dmf(44.0, 8.0, 48.0));
            for _ in 0..SURGE {
                sim.player_step(&mut pl, Vec3::ZERO, false, dt);
                sim.step();
            }
            pl.pos.x / RES as f32 - 44.0
        };
        let (still, flowing) = (run(false), run(true));
        eprintln!("player in the channel: moved {still:.2} dm in still water, {flowing:.2} in the surge");
        assert!(still.abs() < 0.01 && flowing > 1.0, "still {still}, surge {flowing}");
    }

    /// A wheel turns within its rim. Judged by the corners of its box, one
    /// at two thirds of the speed that takes a second pass over all the
    /// bodies would have them all solved twice.
    #[test]
    fn a_wheel_reaches_as_far_as_its_rim() {
        let r = 12 * RES;
        let disc = |p: &IVec3| (p.x * p.x + p.y * p.y) < r * r;
        let all = (0..2 * RES).flat_map(|z| (-r..r).flat_map(move |y| (-r..r).map(move |x| IVec3::new(x, y, z))));
        let cells: Vec<_> = all.filter(disc).map(|p| (p + IVec3::splat(400), PLANKS)).collect();
        let wheel = VoxelBody::from_world_cells(1, &cells);
        let bounds = Collider::new(&wheel).bounds();
        let reach = bounds.radius(wheel.mass.com);
        let corner = (0.5 * (bounds.hi - bounds.lo)).length();
        assert!(reach >= r as f32 && reach < 1.1 * r as f32 && corner > 1.35 * r as f32, "{reach} of {r}, the corner at {corner}");
        let mut p = Physics::new();
        p.pw.gravity = Vec3::ZERO;
        for (rim, passes) in [(0.9, 1), (1.4, 2)] {
            let mut turning = wheel.clone();
            turning.angvel = Vec3::Z * (rim * RES as f32 / reach / crate::sim::DT as f32);
            p.sync(&World::new(), &[], &[]);
            p.sync(&World::new(), &[], &[turning]);
            assert_eq!(spin::slices(&p.pw, &p.handles), passes, "its rim going {rim} cells of the grid a tick");
        }
    }

    /// One that turns fast has the passes it needs, and among many others
    /// those that there is time for: with large ones about, fewer than with
    /// as many chips, and fewest where they lie on each other.
    #[test]
    fn a_crowd_of_large_pieces_has_time_for_few_passes() {
        let slab = |id: u64, dms: i32, at: IVec3| {
            let cells: Vec<_> = block(dm(dms, 1, dms), PLANKS).iter().map(|c| (c.0 + at * RES, c.1)).collect();
            VoxelBody::from_world_cells(id, &cells)
        };
        let passes = |others: u64, dms: i32, way: IVec3| {
            let mut p = Physics::new();
            p.pw.gravity = Vec3::ZERO;
            let mut all: Vec<_> = (1..=others).map(|id| slab(id, dms, way * id as i32)).collect();
            let mut fast = slab(others + 1, 9, IVec3::NEG_X * 20);
            let reach = Collider::new(&fast).bounds().radius(fast.mass.com);
            fast.angvel = Vec3::Y * (5.5 * RES as f32 / reach / crate::sim::DT as f32);
            all.push(fast);
            p.sync(&World::new(), &[], &all);
            p.pw.step();
            spin::slices(&p.pw, &p.handles)
        };
        let (apart, piled) = (IVec3::X * 12, IVec3::Y);
        // (a chip is one box and costs 4, a slab costs 20)
        assert_eq!([passes(0, 9, apart), passes(45, 2, apart), passes(45, 9, apart), passes(120, 2, apart)], [6, 6, 2, 5]);
        // and every point at which they touch one more
        assert_eq!([passes(60, 9, apart), passes(60, 9, piled)], [2, 1]);
    }

    /// A felled crown collides where its wood is; loose leaves alone still lie
    /// on the ground.
    #[test]
    fn crowns_collide_with_their_wood_and_leaves_alone_as_they_are() {
        let mut cells = block(dm(2, 1, 1), LEAVES);
        cells.iter_mut().filter(|c| c.0.x < RES).for_each(|c| c.1 = LOG);
        let body = VoxelBody::from_world_cells(1, &cells);
        let cube = Bounds::of(std::iter::once((IVec3::ZERO, IVec3::splat(RES - 1))));
        assert_eq!(Collider::new(&body).bounds(), cube, "leaves on wood carry nothing");
        cells.retain(|c| c.1 == LEAVES);
        let leaves = VoxelBody::from_world_cells(2, &cells);
        assert_eq!(Collider::new(&leaves).bounds(), cube);
    }

    /// The y, z, x cell order equals sorting the cells.
    #[test]
    fn cells_come_in_storage_order() {
        let mut rng = crate::rng::Rng::new(11);
        for (n, d) in [(400, IVec3::new(9, 13, 7)), (3000, IVec3::new(40, 6, 33)), (5, IVec3::new(3, 3, 3))] {
            let cells: Vec<(IVec3, MaterialId)> =
                (0..n).map(|_| (IVec3::new(rng.range_i32(0, d.x), rng.range_i32(0, d.y), rng.range_i32(0, d.z)), STONE)).collect();
            let b = VoxelBody::from_local(1, d, &cells, Vec3::ZERO, Quat::IDENTITY);
            let mut sorted: Vec<IVec3> = b.solid_cells().map(|(c, _)| c).collect();
            sorted.sort_by_key(|c| (c.y, c.z, c.x));
            assert_eq!(b.solid_cells_yzx().collect::<Vec<_>>(), sorted);
        }
    }
}
