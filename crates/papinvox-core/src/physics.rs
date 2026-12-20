//! Rapier integration for detached voxel bodies.
//!
//! * Each [`VoxelBody`] becomes a dynamic Rapier body with one `Voxels` collider
//!   (0.1 m cells, same frame as the drawn volume) and explicit mass properties
//!   from [`crate::body::mass_properties`] (collider density 0).
//! * Terrain is ONE static `Voxels` collider in global cell keys, so there are no
//!   chunk seams to snag on. It mirrors only *exposed* solid cells (a face touches
//!   air/water) of bricks near bodies, and is edited in place from the world's
//!   change sets every tick, before the physics step (the collider is at the
//!   accepted revision whenever the solver runs).
//! * Units: Rapier works in metres/seconds; the engine in cells.
//! * Resolution: colliders always use 10 cm voxels ("pcells" of `res³` cells,
//!   solid when at least half of their cells are), so the collision cost does not
//!   grow with the render resolution. At res 1 a pcell is a cell.
//! * Deterministic for a given binary: ordered maps on our side, Rapier with
//!   `enhanced-determinism`.

use crate::body::{cell_m, VoxelBody};

use crate::material::blocks_ray;
use crate::world::{Brick, ChangeSet, MaterialId, World, BRICK};
use glam::{IVec3, Vec3};
use rapier3d::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

mod contacts;
mod manifolds;
mod spin;
pub(crate) use contacts::Collision;

pub const GRAVITY_MS2: f32 = 9.81;

/// How hard the walking player pushes a body, N (a braced shove).
pub const PUSH_FORCE_N: f32 = 1000.0;
/// How hard the player pulls a held body towards where it holds it, N.
pub const HOLD_FORCE_N: f32 = 900.0;
/// The heaviest body the player can lift off the ground, kg.
pub const HOLD_MAX_KG: f32 = 60.0;
/// The largest impulse of a throw, N·s (up to 10 kg leave at 12 m/s, 20 kg at 6).
pub const THROW_IMPULSE_NS: f32 = 120.0;

/// Collider voxel size: 10 cm at every resolution.
fn pcell_m() -> f32 {
    cell_m() * crate::res() as f32
}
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
/// Terrain within this many cells of a body's AABB is mirrored into the collider
/// (plus the distance the body can travel in two ticks).
const MARGIN_CELLS: f32 = 3.0; // × res: 30 cm
/// Bodies falling this far below the world are removed (cells counted as lost).
pub const KILL_Y_CELLS: f32 = -200.0;

const NEIGH: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
/// The 3×3×3 brick neighbourhood (including the centre).
const NEIGH27: [IVec3; 27] = {
    let mut a = [IVec3::ZERO; 27];
    let mut i = 0;
    while i < 27 {
        a[i] = IVec3::new(i as i32 % 3 - 1, (i as i32 / 3) % 3 - 1, i as i32 / 9 - 1);
        i += 1;
    }
    a
};

#[derive(Default, Clone, Debug)]
pub struct PhysicsStats {
    pub bricks_mirrored: usize,
    /// Time spent mirroring new bricks this tick / worst tick (µs).
    pub last_mirror_us: u64,
    pub max_mirror_us: u64,
    pub terrain_voxels: usize,
    pub cell_updates: u64,
    pub last_sync_us: u64,
    pub max_sync_us: u64,
    pub last_step_us: u64,
    pub max_step_us: u64,
    pub body_rebuilds: u64,
    /// Buoyancy/drag sampling.
    pub last_water_us: u64,
    pub max_water_us: u64,
    pub sum_water_us: u64,
    pub water_calls: u64,
}

struct Handle {
    rb: RigidBodyHandle,
    revision: u64,
    /// Remaining 10 cm voxels at the current occupancy threshold.
    collider_cells: usize,
    /// Local collider bounds, excluding non-colliding leaves. Removing cells
    /// in place keeps these bounds conservative until the next rebuild.
    bounds: (Vec3, Vec3),
    threshold: i32,
    structural_only: bool,
    /// Built from the current shape on its first contact with water.
    samples: Option<Vec<WaterSample>>,
    /// Submerged volume at the last water query, m³.
    submerged: f32,
    /// Last result and the water revision around the body when it was taken.
    last: WaterForce,
    water_rev: Option<u64>,
    /// Floating out of balance and touching nothing at the last query.
    unbalanced: bool,
    /// Lain still a while: it may sleep with its ends still quivering.
    settled: bool,
    /// Velocity, spin and centre of mass (m/s, rad/s, m) going into the
    /// last step (see [`Physics::impacts`]).
    pre: (Vec3, Vec3, Vec3),
    pre_pose: Pose,
    may_hit: bool,
    /// Collides as a few boxes and not as a grid of cells.
    boxed: bool,
}

/// How far ahead a moving body's contacts are looked for under rule 7: one
/// step at 36 m/s.
const SOFT_CCD_M: f32 = 0.6;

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

/// The deepest step in the water level that pushes a body, m.
const MAX_HEAD_M: f32 = 2.0;

/// Most water samples per body: bigger bodies sample 20/40/.. cm blocks.
const MAX_WATER_SAMPLES: usize = 1500;

struct WaterSample {
    centre: Vec3,
    extent: Vec3,
    share: f32,
}

fn drag_rate(relative: Vec3) -> f32 {
    // Quadratic resistance at speed, capped for light objects hitting water.
    WATER_DRAG + (0.55 * relative.length()).min(3.0)
}

/// Rule 8: water faster than this past a body goes on taking hold of it,
/// m/s (a fall on a wheel, a ball shot into a lake), up to this much more.
const FAST_WATER_MS: f32 = 3.0;
const FAST_DRAG: f32 = 10.0;

fn fast_drag(relative: Vec3) -> f32 {
    (1.5 * (relative.length() - FAST_WATER_MS)).clamp(0.0, FAST_DRAG)
}

/// Integrate the actual displaced volume in 10 cm blocks. Collider cells are
/// rounded by majority and can miss the edges of a thin floating board.
fn water_samples(body: &VoxelBody) -> Vec<WaterSample> {
    let mut width = crate::res();
    let dims = loop {
        let d = (body.dims - IVec3::ONE) / width + IVec3::ONE;
        if i64::from(d.x) * i64::from(d.y) * i64::from(d.z) <= MAX_WATER_SAMPLES as i64 {
            break d;
        }
        width *= 2;
    };
    let mut bins = vec![(Vec3::ZERO, IVec3::MAX, IVec3::MIN, 0u32); dims.element_product() as usize];
    for (cell, _) in body.solid_cells() {
        let q = cell / width;
        let (sum, lo, hi, count) = &mut bins[(q.x + dims.x * (q.y + dims.y * q.z)) as usize];
        *sum += cell.as_vec3();
        *lo = (*lo).min(cell);
        *hi = (*hi).max(cell);
        *count += 1;
    }
    bins.into_iter()
        .filter(|b| b.3 != 0)
        .map(|(sum, lo, hi, n)| WaterSample {
            centre: sum / n as f32 + Vec3::splat(0.5),
            extent: (hi - lo + IVec3::ONE).as_vec3(),
            share: n as f32 / body.solid as f32,
        })
        .collect()
}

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

pub struct Physics {
    pw: PhysicsWorld,
    pub(crate) flexible_crowns: bool,
    /// Bodies brush through the leaves of the terrain (rule 6).
    soft_leaves: bool,
    terrain: ColliderHandle,
    /// Chunk (with ≥ 1 mirrored brick) → world revision the collider reflects.
    chunks: BTreeMap<(i32, i32, i32), u64>,
    /// Mirrored bricks (global brick coords).
    bricks: BTreeSet<(i32, i32, i32)>,
    handles: BTreeMap<u64, Handle>,
    /// Collider cells worked out ahead for bodies about to be inserted.
    ready_keys: BTreeMap<u64, (Vec<IVec3>, SharedShape)>,
    /// Note every body's motion going into a step, for [`Physics::impacts`]
    /// (rule 7).
    pub(crate) track_impacts: bool,
    /// Rule 8: what a joint holds together does not collide, and jointed
    /// bodies are solved with [`JOINT_ITERATIONS`] more iterations.
    stiff_joints: bool,
    /// A thin sheet cannot fill a full 10 cm cube (rule 12).
    thin_contacts: bool,
    /// Symmetric rotation update from rule 15. Older records use the original substeps.
    spin: Option<spin::Spin>,
    reactions: Option<contacts::Reactions>,
    /// A support touching a resting body when loaded is an existing contact.
    resting: Vec<ColliderHandle>,
    motion: JointMotion,
    built_motion: JointMotion,
    mechanisms: BTreeMap<u64, Mechanism>,
    /// Forces applied for one tick, independently of the persistent water load.
    controls: Vec<(RigidBodyHandle, Vec3, Vec3)>,
    /// The fixed body the world ends of joints hold on to.
    anchor: Option<RigidBodyHandle>,
    /// Rapier's joint for each [`crate::joint::Joint`], and what it was made from.
    joints: BTreeMap<u64, (ImpulseJointHandle, [RigidBodyHandle; 2], crate::joint::Joint)>,
    pub stats: PhysicsStats,
}

impl Default for Physics {
    fn default() -> Self {
        Self::new()
    }
}

/// Only revisions that change joint behaviour require rebuilding
/// the constraints of a running simulation.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum JointMotion {
    Legacy,
    /// Rule 10: point controls and dissipative ball joints.
    Coupled,
    /// Rule 11: low-speed rails, springs and shafts.
    Guided,
    /// Rule 14: suspended loads and friction at rope attachments.
    Suspended,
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
    fn collect(joints: &[crate::joint::Joint], bodies: &[VoxelBody], suspended_motion: bool) -> BTreeMap<u64, Self> {
        use crate::joint::{Drive, End, JointKind};
        use std::collections::VecDeque;
        let mut map = BTreeMap::<u64, Self>::new();
        let mut neighbours = BTreeMap::<u64, Vec<(u64, f32)>>::new();
        let mut supports = VecDeque::new();
        for j in joints {
            let swinging = match j.kind {
                JointKind::Hinge | JointKind::Slider | JointKind::Spring => false,
                JointKind::Ball | JointKind::Rope if suspended_motion => true,
                _ => continue,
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
                (arms[0] + arms[1] + cord) * cell_m()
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
        // its small-angle period. Rapier tests half the pose drift per
        // step, so the entire window admits one contact tolerance.
        let default = RigidBodyActivation::default_time_until_sleep();
        let mut window = default;
        let mut velocity = pw.integration_parameters.normalized_allowed_linear_error;
        if let Some(length) = machine.and_then(|m| m.reach) {
            window = window.max(std::f32::consts::PI * (length / GRAVITY_MS2).sqrt());
            velocity /= 2. * window;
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
/// manifold. Falling crowns can brush past branches as before.
struct Contacts<'a> {
    world: Option<&'a World>,
    mechanisms: &'a BTreeMap<u64, Mechanism>,
    /// Collider, height of the stump (cells) and ticks since it came loose.
    trees: &'a [(ColliderHandle, f32, u64)],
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
        let Some(&(_, stump, age)) = self.trees.iter().find(|t| t.0 == a || t.0 == b) else { return };
        let Some(world) = self.world else { return };
        let terrain_first = context.rigid_body1.is_none();
        let Some(m) = context.rigid_mut() else { return };
        // a wall, not a floor
        let sideways = m.normal.y.abs() < 0.7;
        let out = if terrain_first { *m.normal } else { -*m.normal };
        let r = crate::res();
        // what a physics cell is made of: branches thinner than it count
        let made_of = |q: IVec3, f: &dyn Fn(MaterialId) -> bool| (0..r * r * r).any(|i| f(world.material(q * r + IVec3::new(i % r, i / r % r, i / (r * r)))));
        let wood = |q: IVec3| made_of(q, &crate::field::timber);
        let mut i = 0;
        while i < m.solver_contacts.len() {
            let c = &m.solver_contacts[i];
            let p = if terrain_first { c.anchor1 } else { c.anchor2 };
            let q = (p / pcell_m() - out * 0.5).floor().as_ivec3();
            let height = p.y / pcell_m() - stump / r as f32;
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

/// Does `m` stop a body? `soft`: leaves and flowers give way.
#[inline]
fn stops(soft: bool, m: crate::world::MaterialId) -> bool {
    blocks_ray(m) && !(soft && crate::material::is_foliage(m))
}

/// Cells of a brick that stop a body.
fn stop_bits(soft: bool, b: &Brick) -> [u64; BRICK as usize] {
    if soft {
        b.bits_where(&|m| stops(true, m))
    } else {
        b.solid_bits()
    }
}

fn stop_count(soft: bool, b: &Brick) -> i32 {
    if soft {
        stop_bits(true, b).iter().map(|w| w.count_ones() as i32).sum()
    } else {
        b.solid_count() as i32
    }
}

fn solid_or_unloaded(world: &World, p: IVec3, soft: bool) -> bool {
    !world.is_loaded(p) || stops(soft, world.material(p))
}

/// Solid cell with at least one face on air/water (unloaded neighbours count as solid).
fn exposed(world: &World, p: IVec3, soft: bool) -> bool {
    stops(soft, world.material(p)) && NEIGH.iter().any(|&n| !solid_or_unloaded(world, p + n, soft))
}

/// Is the 10 cm pcell `q` (cells `q·r .. q·r + r`) solid? Majority of its cells;
/// unloaded counts as solid. A pcell never straddles a brick (r divides 8).
fn psolid(world: &World, q: IVec3, r: i32, soft: bool) -> bool {
    let p = q * r;
    let gb = p.div_euclid(IVec3::splat(BRICK));
    match world.brick(gb) {
        None => true,
        Some(Brick::Empty) => false,
        Some(Brick::Uniform(m)) => stops(soft, *m),
        // the pcell is the whole brick (1.25 cm): count from the mask
        Some(b) if r == BRICK => 2 * stop_count(soft, b) >= r * r * r,
        Some(b) => {
            let l = p - gb * BRICK;
            let mut n = 0;
            for z in 0..r {
                for y in 0..r {
                    for x in 0..r {
                        let c = l + IVec3::new(x, y, z);
                        n += stops(soft, b.get((c.x + c.y * BRICK + c.z * BRICK * BRICK) as usize)) as i32;
                    }
                }
            }
            2 * n >= r * r * r
        }
    }
}

fn pexposed(world: &World, q: IVec3, r: i32, soft: bool) -> bool {
    psolid(world, q, r, soft) && NEIGH.iter().any(|&n| !psolid(world, q + n, r, soft))
}

/// Collider keys (pcells) of a body: majority rule, or any solid cell when the
/// body is too thin to own a majority pcell.
pub fn body_pcells(cells: impl Iterator<Item = IVec3>, r: i32) -> Vec<IVec3> {
    if r == 1 {
        return cells.collect();
    }
    // floor division; a shift for the usual power-of-two resolutions
    let coarse: Vec<IVec3> = if r.count_ones() == 1 {
        let sh = IVec3::splat(r.trailing_zeros() as i32);
        cells.map(|c| c >> sh).collect()
    } else {
        cells.map(|c| c.div_euclid(IVec3::splat(r))).collect()
    };
    let Some(&first) = coarse.first() else {
        return vec![];
    };
    let (lo, hi) = coarse.iter().fold((first, first), |(a, b), &c| (a.min(c), b.max(c)));
    let size = hi - lo + IVec3::ONE;
    let need = (r * r * r + 1) / 2;
    // counts per coarse cell in a dense box, read out in (x, y, z) key order
    if size.x as i64 * size.y as i64 * size.z as i64 > 1 << 26 {
        let mut count: BTreeMap<(i32, i32, i32), i32> = BTreeMap::new();
        for c in coarse {
            *count.entry(key(c)).or_insert(0) += 1;
        }
        let major: Vec<IVec3> = count.iter().filter(|(_, &n)| n >= need).map(|(&(x, y, z), _)| IVec3::new(x, y, z)).collect();
        return if major.is_empty() { count.keys().map(|&(x, y, z)| IVec3::new(x, y, z)).collect() } else { major };
    }
    let at = |c: IVec3| {
        let d = c - lo;
        ((d.x * size.y + d.y) * size.z + d.z) as usize
    };
    let mut count = vec![0i32; (size.x * size.y * size.z) as usize];
    for &c in &coarse {
        count[at(c)] += 1;
    }
    let cells = |min: i32| {
        count.iter().enumerate().filter(move |(_, &n)| n >= min).map(|(i, _)| {
            let i = i as i32;
            lo + IVec3::new(i / (size.y * size.z), (i / size.z) % size.y, i % size.z)
        })
    };
    let major: Vec<IVec3> = cells(need).collect();
    if major.is_empty() {
        cells(1).collect()
    } else {
        major
    }
}

/// [`body_pcells`] of a body's cells, counted straight off its grid (the
/// cells lie in `0..dims`, so the coarse box is known up front).
pub(crate) fn body_grid_pcells(b: &VoxelBody, r: i32, flexible: bool) -> Vec<IVec3> {
    if r == 1 && !flexible {
        return b.solid_cells().map(|(c, _)| c).collect();
    }
    body_run_pcells(b, r, flexible, |_, _| {})
}

/// Build the coarse collider while emitting the material runs to remove from
/// terrain. A big sparse crown only needs one traversal of its bounding box.
pub(crate) fn body_run_pcells(b: &VoxelBody, r: i32, flexible: bool, run: impl FnMut(IVec3, u32)) -> Vec<IVec3> {
    contact_cells(b, r, flexible, false, run)
}

// A ragged sheet can have one completely filled patch and many
// almost full patches. A majority of a whole cube would discard every
// edge as soon as one patch just qualified, leaving the contact shape
// on one side of the centre of mass. Use the thickness of the sheet
// to measure fill. Keep the same 10 cm grid for all shapes.
fn majority(b: &VoxelBody, r: i32, thin: bool) -> i32 {
    let cell = IVec3::splat(r);
    let span = if thin { b.dims.min(cell) } else { cell };
    (span.element_product() + 1) / 2
}

pub(crate) fn contact_cells(b: &VoxelBody, r: i32, flexible: bool, thin: bool, mut run: impl FnMut(IVec3, u32)) -> Vec<IVec3> {
    if r == 1 {
        for (c, n) in b.solid_runs_yzx() {
            run(c, n);
        }
        let keys: Vec<_> = b.solid_cells().filter(|&(_, m)| !flexible || !crate::material::is_foliage(m)).map(|(c, _)| c).collect();
        return if keys.is_empty() { b.solid_cells().map(|(c, _)| c).collect() } else { keys };
    }
    let size = (b.dims + IVec3::splat(r - 1)) / r;
    let mut count = vec![0i32; size.element_product() as usize];
    // layers of coarse cells (r fine layers each) on all cores for a big
    // body, each with its runs in y, z, x order and its coarse counts
    let layer = |cy: i32| {
        let (mut runs, mut part) = (vec![], vec![0i32; (size.x * size.z) as usize]);
        let d = b.dims;
        let mut row = vec![crate::world::AIR; d.x as usize];
        for y in cy * r..((cy + 1) * r).min(d.y) {
            for z in 0..d.z {
                if !b.cells.row(y, z, &mut row) {
                    continue;
                }
                let cells = &row[..];
                let mut x = 0usize;
                while x < cells.len() {
                    if cells[x] == crate::world::AIR {
                        x += 1;
                        continue;
                    }
                    let s = x;
                    while x < cells.len() && cells[x] != crate::world::AIR {
                        x += 1;
                    }
                    let (c, n) = (IVec3::new(s as i32, y, z), (x - s) as u32);
                    runs.push((c, n));
                    let row = size.x * (c.z / r);
                    let end = c.x + n as i32;
                    for x in c.x / r..=(end - 1) / r {
                        let lo = c.x.max(x * r);
                        let hi = end.min((x + 1) * r);
                        // Clear and render the complete crown, but let soft leaves
                        // bend through contacts. Only wood supports a fallen tree.
                        part[(row + x) as usize] += if flexible {
                            cells[lo as usize..hi as usize].iter().filter(|&&m| !crate::material::is_foliage(m)).count() as i32
                        } else {
                            hi - lo
                        };
                    }
                }
            }
        }
        (runs, part)
    };
    let layers: Vec<i32> = (0..size.y).collect();
    let parts = if b.cells.len() >= 1 << 22 { crate::gen::par_map(&layers, |&y| layer(y)) } else { layers.iter().map(|&y| layer(y)).collect() };
    for (cy, (runs, part)) in parts.into_iter().enumerate() {
        for (c, n) in runs {
            run(c, n);
        }
        for cz in 0..size.z {
            for cx in 0..size.x {
                count[(cx + size.x * (cy as i32 + size.y * cz)) as usize] = part[(cx + size.x * cz) as usize];
            }
        }
    }
    let need = majority(b, r, thin);
    let cells = |min: i32| {
        (0..size.x)
            .flat_map(move |x| (0..size.y).flat_map(move |y| (0..size.z).map(move |z| IVec3::new(x, y, z))))
            .filter(|q| count[(q.x + size.x * (q.y + size.y * q.z)) as usize] >= min)
            .collect::<Vec<_>>()
    };
    let major = cells(need);
    if !major.is_empty() {
        return major;
    }
    let thin = cells(1);
    if flexible && thin.is_empty() {
        // A detached tuft still needs contacts of its own.
        body_pcells(b.solid_cells().map(|(c, _)| c), r)
    } else {
        thin
    }
}

fn coarse_count(b: &VoxelBody, q: IVec3, r: i32, flexible: bool) -> i32 {
    let lo = q * r;
    let hi = (lo + IVec3::splat(r)).min(b.dims);
    let mut count = 0;
    for z in lo.z..hi.z {
        for y in lo.y..hi.y {
            count += (lo.x..hi.x)
                .filter(|&x| {
                    let m = b.cells.get(IVec3::new(x, y, z));
                    m != crate::world::AIR && (!flexible || !crate::material::is_foliage(m))
                })
                .count() as i32;
        }
    }
    count
}

fn collider_bounds(keys: &[IVec3], r: i32) -> (Vec3, Vec3) {
    let (lo, hi) = keys.iter().fold((IVec3::MAX, IVec3::MIN), |(lo, hi), &c| (lo.min(c), hi.max(c)));
    (lo.as_vec3() * r as f32, (hi.as_vec3() + Vec3::ONE) * r as f32)
}

fn mirror_bounds(b: &VoxelBody, (lo, hi): (Vec3, Vec3)) -> (Vec3, Vec3) {
    let centre = b.to_world((lo + hi) * 0.5);
    let h = (hi - lo) * 0.5;
    let span = (b.rot * Vec3::X).abs() * h.x + (b.rot * Vec3::Y).abs() * h.y + (b.rot * Vec3::Z).abs() * h.z;
    (centre - span, centre + span)
}

/// A body of at most this many collider cells that falls into at most
/// [`MAX_BOXES`] boxes collides as those boxes (rule 7).
const MAX_BOX_CELLS: usize = 64;
const MAX_BOXES: usize = 6;

/// These collider cells as a few boxes (corners, inclusive), if they are
/// that simple: rubble, a beam, a slab, an L. Greedy, in the order of the
/// cells: each box grows along x, then y, then z.
fn boxes(keys: &[IVec3]) -> Option<Vec<(IVec3, IVec3)>> {
    if keys.is_empty() || keys.len() > MAX_BOX_CELLS {
        return None;
    }
    let mut left: BTreeSet<(i32, i32, i32)> = keys.iter().map(|k| (k.z, k.y, k.x)).collect();
    let mut out = vec![];
    while let Some(&(z, y, x)) = left.first() {
        if out.len() == MAX_BOXES {
            return None;
        }
        let lo = IVec3::new(x, y, z);
        let mut hi = lo;
        while left.contains(&(z, y, hi.x + 1)) {
            hi.x += 1;
        }
        while (lo.x..=hi.x).all(|x| left.contains(&(z, hi.y + 1, x))) {
            hi.y += 1;
        }
        while (lo.y..=hi.y).all(|y| (lo.x..=hi.x).all(|x| left.contains(&(hi.z + 1, y, x)))) {
            hi.z += 1;
        }
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    left.remove(&(z, y, x));
                }
            }
        }
        out.push((lo, hi));
    }
    Some(out)
}

/// The collider shape of a body with these collider cells (built off the
/// simulation thread for a big part).
pub(crate) fn body_shape(keys: &[IVec3]) -> SharedShape {
    SharedShape::voxels(Vector::splat(pcell_m()), keys)
}

/// Rule 8: the solver iterations a body on a joint gets on top of the
/// usual four. Under a ball 270 times a link, twelve links down, the ball
/// hung 87 cm low with none, 3 cm with 12 and 5 mm with 28.
pub const JOINT_ITERATIONS: usize = 28;
/// Rule 8: a joint snaps under a load it carries for about this long.
pub const SNAP_SECONDS: f32 = 0.1;

impl Physics {
    pub fn new() -> Self {
        let mut pw = PhysicsWorld::new();
        manifolds::configure(&mut pw, true);
        pw.gravity = Vector::new(0.0, -GRAVITY_MS2, 0.0);
        pw.integration_parameters.dt = crate::sim::DT as f32;
        let terrain = pw.insert_collider(ColliderBuilder::voxels(Vector::splat(pcell_m()), &[]).friction(0.8).build(), None);
        Self {
            pw,
            flexible_crowns: false,
            soft_leaves: false,
            terrain,
            chunks: BTreeMap::new(),
            bricks: BTreeSet::new(),
            handles: BTreeMap::new(),
            ready_keys: BTreeMap::new(),
            track_impacts: false,
            stiff_joints: false,
            thin_contacts: true,
            spin: Some(spin::Spin::default()),
            reactions: None,
            resting: Vec::new(),
            motion: JointMotion::Suspended,
            built_motion: JointMotion::Suspended,
            mechanisms: BTreeMap::new(),
            controls: vec![],
            anchor: None,
            joints: BTreeMap::new(),
            stats: PhysicsStats::default(),
        }
    }

    pub(crate) fn set_joint_rules(&mut self, revision: u8) {
        self.stiff_joints = revision >= 8;

        match (revision >= 15, self.spin.is_some()) {
            (true, false) => {
                manifolds::configure(&mut self.pw, true);
                self.spin = Some(spin::Spin::default());
            }
            (false, true) => {
                manifolds::configure(&mut self.pw, false);
                self.spin = None;
                for h in self.handles.values() {
                    self.pw.bodies[h.rb].enable_gyroscopic_forces(true);
                }
            }
            _ => {}
        }
        self.motion = match revision {
            0..=9 => JointMotion::Legacy,
            10 => JointMotion::Coupled,
            11..=13 => JointMotion::Guided,
            _ => JointMotion::Suspended,
        };
    }

    /// The rules of the simulation: do a body's own leaves, and the leaves of
    /// the terrain, give way? A change builds the colliders again.
    pub(crate) fn set_rules(&mut self, flexible_crowns: bool, soft_leaves: bool, thin_contacts: bool) {
        if (self.flexible_crowns, self.soft_leaves, self.thin_contacts) == (flexible_crowns, soft_leaves, thin_contacts) {
            return;
        }
        (self.flexible_crowns, self.soft_leaves, self.thin_contacts) = (flexible_crowns, soft_leaves, thin_contacts);
        if self.bricks.is_empty() && self.handles.is_empty() {
            return;
        }
        let chunks: Vec<IVec3> = self.chunks.keys().map(|&(x, y, z)| IVec3::new(x, y, z)).collect();
        self.forget_chunks(&chunks);
        for h in std::mem::take(&mut self.handles).into_values() {
            self.pw.remove_body(h.rb);
        }
    }

    fn voxels_mut(&mut self) -> &mut rapier3d::parry::shape::Voxels {
        self.pw.colliders[self.terrain].shape_mut().as_voxels_mut().expect("terrain collider is voxels")
    }

    fn set_cell(&mut self, p: IVec3, filled: bool) {
        self.voxels_mut().set_voxel(p, filled);
        self.stats.cell_updates += 1;
    }

    /// Chunks `chunks` came into the world or left it (see [`crate::stream`]):
    /// the terrain mirrored in and next to them is mirrored again from the
    /// world at the next [`Physics::sync`].
    pub(crate) fn forget_chunks(&mut self, chunks: &[IVec3]) {
        let pb = IVec3::splat(BRICK * crate::res());
        let mut gone = BTreeSet::new();
        for &c in chunks {
            self.chunks.remove(&key(c));
            if self.bricks.is_empty() {
                continue;
            }
            let lo = (c * crate::world::CHUNK).div_euclid(pb) - IVec3::ONE;
            let hi = ((c + IVec3::ONE) * crate::world::CHUNK - IVec3::ONE).div_euclid(pb) + IVec3::ONE;
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        if self.bricks.contains(&(x, y, z)) {
                            gone.insert((x, y, z));
                        }
                    }
                }
            }
        }
        for (x, y, z) in gone {
            self.bricks.remove(&(x, y, z));
            let o = IVec3::new(x, y, z) * BRICK;
            for k in 0..BRICK * BRICK * BRICK {
                let q = o + IVec3::new(k % BRICK, (k / BRICK) % BRICK, k / (BRICK * BRICK));
                self.voxels_mut().set_voxel(q, false);
            }
        }
        self.stats.bricks_mirrored = self.bricks.len();
    }

    /// Mirror one 8³-pcell block ("pbrick"; a brick at res 1) into the terrain
    /// collider: its exposed pcells.
    fn load_brick(&mut self, world: &World, gb: IVec3) {
        self.bricks.insert(key(gb));
        self.stats.bricks_mirrored = self.bricks.len();
        let (r, soft) = (crate::res(), self.soft_leaves);
        // chunks covered by this pbrick (one at res 1)
        let c0 = (gb * BRICK * r).div_euclid(IVec3::splat(crate::world::CHUNK));
        let c1 = ((gb + IVec3::ONE) * BRICK * r - IVec3::ONE).div_euclid(IVec3::splat(crate::world::CHUNK));
        // An air-only interior cannot contain an exposed solid, whatever
        // its neighbours hold. Still mirror its revision: a later edit may
        // add the first solid. Unloaded chunks are conservatively solid.
        let mut empty = true;
        for z in c0.z..=c1.z {
            for y in c0.y..=c1.y {
                for x in c0.x..=c1.x {
                    let c = IVec3::new(x, y, z);
                    if let Some(ch) = world.chunk(c) {
                        self.chunks.entry(key(c)).or_insert(ch.revision);
                        empty &= ch.is_collapsed() && matches!(ch.brick(0), Brick::Empty);
                    } else {
                        empty = false;
                    }
                }
            }
        }
        if empty {
            return;
        }
        if r > 1 {
            // solid map of the pbrick plus a one-pcell border, then exposed pcells
            const N: i32 = BRICK + 2;
            let base = gb * BRICK - IVec3::ONE;
            let mut g = [false; (N * N * N) as usize];
            if r == BRICK {
                // One render brick per physics cell. Read each chunk once,
                // including the one-cell halo, without expanding 512-bit masks.
                let hi = base + IVec3::splat(N);
                let first = base.div_euclid(IVec3::splat(4));
                let last = (hi - IVec3::ONE).div_euclid(IVec3::splat(4));
                for cz in first.z..=last.z {
                    for cy in first.y..=last.y {
                        for cx in first.x..=last.x {
                            let coord = IVec3::new(cx, cy, cz);
                            let chunk = world.chunk(coord);
                            let origin = coord * 4;
                            let lo = base.max(origin);
                            let end = hi.min(origin + IVec3::splat(4));
                            let uniform = match chunk {
                                None => Some(true),
                                Some(c) if c.is_collapsed() => Some(stop_count(soft, c.brick(0)) >= 256),
                                _ => None,
                            };
                            if uniform == Some(false) {
                                continue;
                            }
                            for z in lo.z..end.z {
                                for y in lo.y..end.y {
                                    for x in lo.x..end.x {
                                        let p = IVec3::new(x, y, z);
                                        let d = p - base;
                                        let l = p - origin;
                                        g[(d.x + N * (d.y + N * d.z)) as usize] =
                                            uniform.unwrap_or_else(|| stop_count(soft, chunk.unwrap().brick((l.x + 4 * l.y + 16 * l.z) as usize)) >= 256);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // fast path: all air, or all solid, around here (most of the box
                // around a falling tree crown is open sky)
                let (b0, b1) = ((base * r).div_euclid(IVec3::splat(BRICK)), ((base + IVec3::splat(N)) * r - IVec3::ONE).div_euclid(IVec3::splat(BRICK)));
                let (mut any_air, mut any_solid) = (false, false);
                'scan: for z in b0.z..=b1.z {
                    for y in b0.y..=b1.y {
                        for x in b0.x..=b1.x {
                            match world.brick(IVec3::new(x, y, z)) {
                                None => any_solid = true,
                                Some(Brick::Empty) => any_air = true,
                                Some(Brick::Uniform(m)) if stops(soft, *m) => any_solid = true,
                                Some(Brick::Uniform(_)) => any_air = true,
                                Some(_) => {
                                    any_air = true;
                                    any_solid = true;
                                }
                            }
                            if any_air && any_solid {
                                break 'scan;
                            }
                        }
                    }
                }
                if !(any_air && any_solid) {
                    return;
                }
                // each world brick's solid cells as bits, once (unloaded: all solid)
                let span = b1 - b0 + IVec3::ONE;
                let bits: Vec<[u64; BRICK as usize]> = (0..span.x * span.y * span.z)
                    .map(|i| {
                        let b = b0 + IVec3::new(i % span.x, (i / span.x) % span.y, i / (span.x * span.y));
                        world.brick(b).map_or([u64::MAX; BRICK as usize], |br| stop_bits(soft, br))
                    })
                    .collect();
                // majority of the r³ cells of a pcell, counted off the bits
                let row = (1u64 << r) - 1;
                for z in 0..N {
                    for y in 0..N {
                        for x in 0..N {
                            let p = (base + IVec3::new(x, y, z)) * r;
                            let b = p.div_euclid(IVec3::splat(BRICK));
                            let l = p - b * BRICK;
                            let d = b - b0;
                            let slices = &bits[(d.x + d.y * span.x + d.z * span.x * span.y) as usize];
                            let mask = (0..r).fold(0u64, |m, j| m | (row << l.x) << (8 * (l.y + j)));
                            let n: u32 = (0..r).map(|k| (slices[(l.z + k) as usize] & mask).count_ones()).sum();
                            g[(x + y * N + z * N * N) as usize] = 2 * n as i32 >= r * r * r;
                        }
                    }
                }
            }
            let at = |l: IVec3| g[(l.x + l.y * N + l.z * N * N) as usize];
            let mut cells = vec![];
            for z in 1..=BRICK {
                for y in 1..=BRICK {
                    for x in 1..=BRICK {
                        let l = IVec3::new(x, y, z);
                        if at(l) && NEIGH.iter().any(|&n| !at(l + n)) {
                            cells.push(base + l);
                        }
                    }
                }
            }
            let vox = self.voxels_mut();
            for &q in &cells {
                vox.set_voxel(q, true);
            }
            self.stats.terrain_voxels += cells.len();
            return;
        }
        let solid_m = |b: &Brick| matches!(b, Brick::Uniform(m) if stops(soft, *m));
        match world.brick(gb) {
            None | Some(Brick::Empty) => return,
            Some(Brick::Uniform(m)) if !stops(soft, *m) => return,
            _ => {}
        }
        let mut nb: [Option<&Brick>; 27] = [None; 27];
        for (i, slot) in nb.iter_mut().enumerate() {
            let i = i as i32;
            *slot = world.brick(gb + IVec3::new(i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1));
        }
        let uniform_solid = nb[13].is_some_and(solid_m);
        // fast path: solid brick boxed in by solid (or unloaded) bricks has no exposed cell
        if uniform_solid && [14, 12, 16, 10, 22, 4].iter().all(|&i| nb[i].is_none_or(solid_m)) {
            return;
        }
        let solid = |l: IVec3| -> bool {
            let b = l.div_euclid(IVec3::splat(BRICK)) + IVec3::ONE;
            match nb[(b.x + b.y * 3 + b.z * 9) as usize] {
                None => true, // unloaded: unknown support counts as solid
                Some(br) => {
                    let cl = l.rem_euclid(IVec3::splat(BRICK));
                    stops(soft, br.get((cl.x + cl.y * BRICK + cl.z * BRICK * BRICK) as usize))
                }
            }
        };
        let mut cells = vec![];
        for z in 0..BRICK {
            for y in 0..BRICK {
                for x in 0..BRICK {
                    let shell = x == 0 || y == 0 || z == 0 || x == BRICK - 1 || y == BRICK - 1 || z == BRICK - 1;
                    if uniform_solid && !shell {
                        continue;
                    }
                    let l = IVec3::new(x, y, z);
                    if solid(l) && NEIGH.iter().any(|&n| !solid(l + n)) {
                        cells.push(gb * BRICK + l);
                    }
                }
            }
        }
        let vox = self.voxels_mut();
        for &p in &cells {
            vox.set_voxel(p, true);
        }
        self.stats.terrain_voxels += cells.len();
    }

    /// Bring the terrain collider and the Rapier bodies up to date with the
    /// engine state. Call once per tick, after all edits, before [`Physics::step`].
    pub fn sync(&mut self, world: &World, changes: &[ChangeSet], bodies: &[VoxelBody]) {
        let t = std::time::Instant::now();
        // 1. world edits → collider cells (+ neighbours whose exposure changed)
        // only cells in or next to a mirrored brick matter; decide that per brick
        let (r, soft) = (crate::res(), self.soft_leaves);
        let pb = IVec3::splat(BRICK * r); // cells per pbrick
        let mut near = crate::fasthash::FastMap::default();
        if !self.bricks.is_empty() {
            for cs in changes {
                // Dense cuts have many rows per brick. Every render brick
                // belongs to one physics brick, so use the shorter list
                // for broad phase only. Exact runs still decide exposure.
                if !cs.bricks.is_empty() && cs.bricks.len() < cs.runs.len() {
                    for &b in &cs.bricks {
                        near.insert(key(b.div_euclid(IVec3::splat(r))), false);
                    }
                    continue;
                }
                for run in &cs.runs {
                    if self.flexible_crowns && stops(soft, run.old) == stops(soft, run.new) {
                        continue;
                    }
                    for (p, _) in run.segments(pb.x) {
                        near.entry(key(p.div_euclid(pb))).or_insert(false);
                    }
                }
            }
            for (&(x, y, z), v) in near.iter_mut() {
                let gb = IVec3::new(x, y, z);
                *v = NEIGH27.iter().any(|&d| self.bricks.contains(&key(gb + d)));
            }
        }
        let mut centres = crate::fasthash::FastSet::default();
        let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
        let mirrored = near.values().any(|&v| v);
        for cs in changes {
            for run in if mirrored { &cs.runs[..] } else { &[] } {
                if self.flexible_crowns && stops(soft, run.old) == stops(soft, run.new) {
                    continue;
                }
                for (p, l) in run.segments(pb.x) {
                    if !near.get(&key(p.div_euclid(pb))).copied().unwrap_or(false) {
                        continue;
                    }
                    let (q0, q1) = (p.div_euclid(IVec3::splat(r)), l.div_euclid(IVec3::splat(r)));
                    for qx in q0.x..=q1.x {
                        let q = IVec3::new(qx, q0.y, q0.z);
                        centres.insert(q);
                    }
                    lo = lo.min(p);
                    hi = hi.max(l);
                }
            }
            for c in &cs.chunks {
                if let Some(r) = self.chunks.get_mut(&key(*c)) {
                    *r = cs.revision;
                }
            }
        }
        // Expand each 10 cm cell just once even at high render resolution.
        // Restore the previous ordered-set traversal before touching physics.
        let mut touched = BTreeSet::new();
        for q in centres {
            touched.insert(key(q));
            for n in NEIGH {
                touched.insert(key(q + n));
            }
        }
        for (x, y, z) in touched {
            let q = IVec3::new(x, y, z);
            if self.bricks.contains(&key(q.div_euclid(IVec3::splat(BRICK)))) {
                let e = if r == 1 { exposed(world, q, soft) } else { pexposed(world, q, r, soft) };
                self.set_cell(q, e);
            }
        }
        // 2. mirror terrain around every body (sleeping ones too: they rest on it)
        let tm = std::time::Instant::now();
        for b in bodies {
            // At fine resolutions a tree's flexible crown can dwarf its
            // actual collider. Mirror the terrain around the solid shape.
            let bounds = if r == BRICK && self.flexible_crowns {
                self.handles
                    .get(&b.id)
                    .filter(|h| h.revision == b.revision)
                    .map(|h| h.bounds)
                    .or_else(|| self.ready_keys.get(&b.id).filter(|(k, _)| !k.is_empty()).map(|(keys, _)| collider_bounds(keys, r)))
            } else {
                None
            };
            let world_box = bounds.map_or_else(|| b.world_aabb(), |a| mirror_bounds(b, a));
            let (bl, bh) = if self.spin.is_some() { spin::swept_bounds(b, bounds.unwrap_or((Vec3::ZERO, b.dims.as_vec3())), world_box) } else { world_box };
            let m = MARGIN_CELLS * crate::res() as f32 + b.linvel.length() / cell_m() * crate::sim::DT as f32 * 2.0;
            let b0 = (bl - Vec3::splat(m)).floor().as_ivec3().div_euclid(pb);
            let b1 = (bh + Vec3::splat(m)).floor().as_ivec3().div_euclid(pb);
            for z in b0.z..=b1.z {
                for y in b0.y..=b1.y {
                    for x in b0.x..=b1.x {
                        let gb = IVec3::new(x, y, z);
                        if !self.bricks.contains(&key(gb)) {
                            self.load_brick(world, gb);
                        }
                    }
                }
            }
        }
        self.stats.last_mirror_us = tm.elapsed().as_micros() as u64;
        self.stats.max_mirror_us = self.stats.max_mirror_us.max(self.stats.last_mirror_us);
        // 3. bodies: insert new, rebuild changed shapes, drop removed ones
        let live: BTreeSet<u64> = bodies.iter().map(|b| b.id).collect();
        let gone: Vec<u64> = self.handles.keys().filter(|id| !live.contains(id)).copied().collect();
        for id in gone {
            let h = self.handles.remove(&id).unwrap();
            self.pw.remove_body(h.rb);
        }
        for b in bodies {
            if self.handles.get(&b.id).is_some_and(|h| h.revision == b.revision) {
                continue;
            }
            if self.shed_body(b) || self.patch_body(b) {
                continue;
            }
            if let Some(h) = self.handles.remove(&b.id) {
                self.pw.remove_body(h.rb);
                self.stats.body_rebuilds += 1;
            }
            let (keys, shape) = match self.ready_keys.remove(&b.id) {
                Some((keys, shape)) => (keys, shape),
                None => {
                    let keys = if self.thin_contacts && b.dims.min_element() < r {
                        contact_cells(b, r, self.flexible_crowns, true, |_, _| {})
                    } else {
                        body_grid_pcells(b, r, self.flexible_crowns)
                    };
                    let shape = body_shape(&keys);
                    (keys, shape)
                }
            };
            let rb = self.insert_body(b, shape, &keys);
            let r = crate::res();
            let majority = majority(b, r, self.thin_contacts);
            // A leaf-only part falls back to all cells. Keep that same
            // occupancy rule when carving in place, including thin parts.
            let first = keys.first().copied().unwrap_or_default();
            let structural_only = self.flexible_crowns && coarse_count(b, first, r, true) > 0;
            let threshold = if coarse_count(b, first, r, structural_only) >= majority { majority } else { 1 };
            self.handles.insert(
                b.id,
                Handle {
                    rb,
                    revision: b.revision,
                    collider_cells: keys.len(),
                    bounds: if keys.is_empty() { (Vec3::ZERO, b.dims.as_vec3()) } else { collider_bounds(&keys, r) },
                    structural_only,
                    threshold,
                    samples: None,
                    submerged: 0.0,
                    last: WaterForce::default(),
                    water_rev: None,
                    unbalanced: false,
                    settled: false,
                    pre: (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
                    pre_pose: Pose::from_parts(Vec3::ZERO, glam::Quat::IDENTITY),
                    may_hit: false,
                    boxed: self.pw.bodies[rb].colliders().iter().all(|&c| self.pw.colliders[c].shape().as_voxels().is_none()),
                },
            );
        }
        // 4. wake bodies near edited terrain (a support may have been dug away)
        if !mirrored && !bodies.is_empty() {
            // Nothing was mirrored yet (the first tick after a load): the
            // edit still took a support away.
            for run in changes.iter().flat_map(|cs| &cs.runs) {
                if self.flexible_crowns && stops(soft, run.old) == stops(soft, run.new) {
                    continue;
                }
                for (p, l) in run.segments(pb.x) {
                    lo = lo.min(p);
                    hi = hi.max(l);
                }
            }
        }
        if lo.x <= hi.x {
            let (l, h) = (lo.as_vec3() - Vec3::splat(2.0), hi.as_vec3() + Vec3::splat(3.0));
            for b in bodies {
                let (bl, bh) = b.world_aabb();
                if bl.cmple(h).all() && bh.cmpge(l).all() {
                    if let Some(hd) = self.handles.get(&b.id) {
                        self.pw.wake_up(hd.rb, true);
                    }
                }
            }
        }
        self.stats.last_sync_us = t.elapsed().as_micros() as u64;
        self.stats.max_sync_us = self.stats.max_sync_us.max(self.stats.last_sync_us);
    }

    /// Collider cells and shape for body `id`, worked out ahead (the body's shape must
    /// not change before it is inserted).
    pub(crate) fn set_ready_keys(&mut self, id: u64, keys: Vec<IVec3>, shape: SharedShape) {
        self.ready_keys.insert(id, (keys, shape));
    }

    /// A carve only removes material. An occupied collider cell can disappear
    /// inside the edited box; nothing outside it changes unless the last
    /// majority cell disappears and the thin-shape fallback takes over.
    fn patch_body(&mut self, b: &VoxelBody) -> bool {
        let Some(h) = self.handles.get_mut(&b.id) else { return false };
        let Some((_, lo, hi)) = b.edit_bounds.filter(|&(rev, _, _)| h.revision == rev && b.revision == rev + 1) else { return false };
        let r = crate::res();
        let (lo, hi) = (lo / r, hi / r);
        let size = hi - lo + IVec3::ONE;
        if i64::from(size.x) * i64::from(size.y) * i64::from(size.z) > h.collider_cells.max(4096) as i64 {
            return false;
        }
        let rb = &mut self.pw.bodies[h.rb];
        // (a box collider is built again)
        let Some(vox) = self.pw.colliders[rb.colliders()[0]].shape_mut().as_voxels_mut() else { return false };
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let q = IVec3::new(x, y, z);
                    if vox.voxel_state(q).is_some_and(|s| !s.is_empty()) && coarse_count(b, q, r, h.structural_only) < h.threshold {
                        vox.set_voxel(q, false);
                        h.collider_cells -= 1;
                    }
                }
            }
        }
        if h.collider_cells == 0 {
            return false;
        }
        rb.set_additional_mass_properties(MassProperties::with_inertia_matrix(b.mass.com * cell_m(), b.mass.mass_kg, b.mass.inertia), true);
        rb.recompute_mass_properties_from_colliders(&self.pw.colliders);
        rb.set_linvel(b.linvel, true);
        rb.set_angvel(b.angvel, true);
        h.revision = b.revision;
        h.samples = None;
        h.water_rev = None;
        true
    }

    /// A piece that only lost leaves: its collider is wood already, so just
    /// its weight changes, without waking it.
    fn shed_body(&mut self, b: &VoxelBody) -> bool {
        let Some(h) = self.handles.get_mut(&b.id) else { return false };
        if !h.structural_only || !b.shed_bricks.as_ref().is_some_and(|(rev, _)| *rev == h.revision && b.revision == rev + 1) {
            return false;
        }
        let rb = &mut self.pw.bodies[h.rb];
        rb.set_additional_mass_properties(MassProperties::with_inertia_matrix(b.mass.com * cell_m(), b.mass.mass_kg, b.mass.inertia), false);
        rb.recompute_mass_properties_from_colliders(&self.pw.colliders);
        if !rb.is_sleeping() {
            rb.set_linvel(b.linvel, false);
        }
        h.revision = b.revision;
        h.samples = None;
        h.water_rev = None;
        true
    }

    /// Let `b` rest, or stir again. The far end of something long quivers
    /// on its contacts enough to keep it awake for good, though it goes
    /// nowhere: once it has lain still a while it may sleep at a looser
    /// threshold, which the solver applies so that what lies on it and
    /// under it stays in step. Not in water, which carries it.
    pub(crate) fn settle(&mut self, b: &VoxelBody, rests: bool) {
        if self.mechanisms.contains_key(&b.id) {
            return;
        }
        let Some(h) = self.handles.get_mut(&b.id) else { return };
        let rests = rests && h.submerged == 0.0;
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

    /// Turn body `id` a little faster, about `pivot` (global cells).
    pub(crate) fn urge(&mut self, id: u64, dw: Vec3, pivot: Vec3) {
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let arm = rb.center_of_mass() - pivot * cell_m();
        rb.set_angvel(rb.angvel() + dw, true);
        rb.set_linvel(rb.linvel() + dw.cross(arm), true);
    }

    fn insert_body(&mut self, b: &VoxelBody, shape: SharedShape, keys: &[IVec3]) -> RigidBodyHandle {
        let mp = MassProperties::with_inertia_matrix(b.mass.com * cell_m(), b.mass.mass_kg, b.mass.inertia);
        let rb = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(if self.spin.is_some() { b.position_m() } else { b.pos * cell_m() }, b.rot))
            .linvel(b.linvel)
            .angvel(b.angvel)
            .sleeping(b.sleeping)
            .additional_mass_properties(mp)
            // (rule 7 looks ahead for the contacts of whatever is fast instead:
            // sweeping every box of a landing heap costs a step of 20 ms)
            .ccd_enabled(b.solid < 64 && !self.track_impacts)
            .user_data(b.id as u128)
            .build();
        let h = self.pw.insert_body(rb);
        // rest sooner: pieces in a pile jostle each other for seconds below
        // Rapier's default thresholds (5 cm/s, 0.5 rad/s)
        let act = self.pw.bodies[h].activation_mut();
        act.normalized_linear_threshold = SLEEP_LINEAR_MS;
        act.angular_threshold = SLEEP_ANGULAR;
        // rule 7: a piece made of a few boxes is those boxes to the solver
        // too, which finds their contacts ten times sooner than those of a
        // grid of cells (1000 pieces of rubble: 16 ms a step to 1.5 ms)
        let cols = match self.track_impacts.then(|| boxes(keys)).flatten() {
            Some(boxes) => boxes
                .iter()
                .map(|&(lo, hi)| {
                    let (lo, hi) = (lo.as_vec3() * pcell_m(), (hi + IVec3::ONE).as_vec3() * pcell_m());
                    ColliderBuilder::cuboid((hi.x - lo.x) * 0.5, (hi.y - lo.y) * 0.5, (hi.z - lo.z) * 0.5).translation((lo + hi) * 0.5)
                })
                .collect(),
            None => vec![ColliderBuilder::new(shape)],
        };
        for col in cols {
            let c = self.pw.insert_collider(col.density(0.0).friction(0.7).restitution(0.05).build(), Some(h));
            if self.spin.is_some() && b.sleeping {
                self.pw.colliders[c].set_active_hooks(ActiveHooks::FILTER_CONTACT_PAIRS);
                self.resting.push(c);
            }
        }
        if self.motion >= JointMotion::Coupled {
            // Controls can arrive in the same tick as the body, before
            // the solver would normally refresh its inertia and centre.
            self.pw.bodies[h].recompute_mass_properties_from_colliders(&self.pw.colliders);
        }
        h
    }

    /// Buoyancy and drag from the water volume, set as the bodies' user
    /// force and torque for the next step, with the push of a step in the
    /// water level across the body. Each sample carries the occupied volume
    /// of its block. (What the bodies do to the water: [`crate::water::Water::obstruct`].)
    pub fn apply_water(&mut self, world: &World, water: &mut crate::water::Water, bodies: &[VoxelBody]) -> Vec<WaterForce> {
        self.apply_water_with_drag(world, water, bodies, true, true)
    }

    pub(crate) fn apply_water_with_drag(
        &mut self,
        world: &World,
        water: &mut crate::water::Water,
        bodies: &[VoxelBody],
        speed_dependent: bool,
        pressure: bool,
    ) -> Vec<WaterForce> {
        let t = std::time::Instant::now();
        let g = -self.pw.gravity.y;
        let cm = cell_m();
        let mut out = Vec::with_capacity(bodies.len());
        let mut heads: crate::fasthash::FastMap<IVec3, f32> = Default::default();
        for b in bodies {
            let Some(h) = self.handles.get_mut(&b.id) else {
                out.push(WaterForce::default());
                continue;
            };
            let Some(cols) = self.pw.bodies.get(h.rb).map(|rb| rb.colliders().to_vec()).filter(|c| !c.is_empty()) else {
                out.push(WaterForce::default());
                continue;
            };
            let rb = &mut self.pw.bodies[h.rb];
            // cheap exits: no water anywhere near, or asleep with the water around unchanged
            let (lo, hi) = b.world_aabb();
            let (wet, rev) = water.region(lo, hi);
            let jet = water.impacts.get(&b.id).copied();
            if !wet && jet.is_none() {
                if h.submerged > 0.0 && rb.is_sleeping() {
                    rb.wake_up(true);
                }
                rb.reset_forces(false);
                rb.reset_torques(false);
                h.submerged = 0.0;
                h.last = WaterForce::default();
                h.water_rev = None;
                h.unbalanced = false;
                out.push(h.last);
                continue;
            }
            if jet.is_none() && rb.is_sleeping() && h.water_rev == Some(rev) && !h.unbalanced {
                out.push(h.last);
                continue;
            }
            h.water_rev = Some(rev);
            let touching = cols.iter().any(|&col| self.pw.narrow_phase.contact_pairs_with(col).any(|c| c.has_any_active_contact()));
            let pose = *rb.position();
            // from the pose, not rb.center_of_mass(): that is only refreshed by a step
            let com = pose.rotation * (b.mass.com * cm) + pose.translation;
            let (v, w) = (rb.linvel(), rb.angvel());
            let vol = b.solid as f32 * cm * cm * cm;
            let mut wf = WaterForce::default();
            let mut moment = Vec3::ZERO;
            // the drag may take a third of the relative speed in a step, no
            // more: of a light body all of whose volume is in the water
            let wet = h.submerged.max(0.1 * vol);
            let most_drag = b.mass.mass_kg / (3.0 * crate::sim::DT as f32 * WATER_DENSITY * wet);
            let local_up = (pose.rotation.inverse() * Vec3::Y).abs();
            for sample in h.samples.get_or_insert_with(|| water_samples(b)).iter() {
                let p = pose.rotation * (sample.centre * cm) + pose.translation;
                let height = local_up.dot(sample.extent) * cm;
                // A free stream transfers momentum at its intercepted
                // surface. It has no static head or displaced-water spring.
                if water.in_fall(p / cm) {
                    continue;
                }
                let (fill, vw) = water.sample_h(world, p / cm, height);
                let arm = p - com;
                if pressure {
                    // Deeper water on one side than on the other: what a
                    // body holding water back, or met by a surge, is pushed
                    // with. Over the 20 cm the level steps across.
                    let drop = water.head_drop(world, p / cm, &mut heads);
                    if drop != Vec3::ZERO {
                        let f = drop.clamp_length_max(MAX_HEAD_M) * (WATER_DENSITY * g * sample.share * vol / 0.2);
                        wf.force += f;
                        wf.torque += arm.cross(f);
                    }
                }
                if fill == 0.0 {
                    continue;
                }
                let dv = fill * sample.share * vol;
                let vp = v + w.cross(arm);
                let vw = if pressure { water.current(p / cm) } else { vw };
                let relative = vp - vw;
                let drag = match (speed_dependent, pressure) {
                    (_, true) => (drag_rate(relative) + fast_drag(relative)).min(most_drag.max(WATER_DRAG)),
                    (true, _) => drag_rate(relative),
                    _ => WATER_DRAG,
                };
                let mut f = Vec3::Y * (WATER_DENSITY * g * dv) - relative * (drag * WATER_DENSITY * dv);
                if fill < 1.0 {
                    // A shallow waterline is a stiff spring: the same vertical
                    // displacement changes more of a thin plank's buoyancy.
                    // Damp heave and roll locally, without opposing downstream drift.
                    let rate = (g / height).sqrt();
                    f.y -= relative.y * WATER_DENSITY * dv * rate;
                }
                wf.force += f;
                wf.torque += arm.cross(f);
                wf.submerged += dv;
                moment += p * dv;
            }
            if wf.submerged > 0.0 {
                wf.centre = moment / wf.submerged;
                wf.fraction = wf.submerged / vol;
            }
            // A sleeping body wakes when the water around it changed, or when it
            // was put to sleep mid-bob: in water, touching nothing, forces out of
            // balance. (A stone resting on a river bed is touching and may sleep.)
            let weight = b.mass.mass_kg * g;
            let unbalanced = wf.submerged > 0.0 && !touching && (wf.force.y - weight).abs() > 0.02 * weight;
            let current_changed = (wf.force - h.last.force).with_y(0.0).length() > 0.02 * weight;
            if let Some(jet) = jet {
                let (force, torque) = jet.load(b);
                wf.force += force;
                wf.torque += torque;
            }
            let wake = jet.is_some() || (wf.submerged - h.submerged).abs() > 0.02 * vol || (rb.is_sleeping() && (unbalanced || current_changed));
            h.unbalanced = unbalanced;
            h.submerged = wf.submerged;
            rb.reset_forces(false);
            rb.reset_torques(false);
            rb.add_force(wf.force, wake);
            rb.add_torque(wf.torque, wake);
            h.last = wf;
            out.push(wf);
        }
        self.stats.last_water_us = t.elapsed().as_micros() as u64;
        self.stats.max_water_us = self.stats.max_water_us.max(self.stats.last_water_us);
        self.stats.sum_water_us += self.stats.last_water_us;
        self.stats.water_calls += 1;
        out
    }

    pub fn step(&mut self) {
        self.step_falling(None, &[]);
    }

    /// One step in which the bodies `falling` (id, height of the stump in
    /// cells, ticks on its way) pass the branches of the trees of `world`.
    pub(crate) fn step_falling(&mut self, world: Option<&World>, falling: &[(u64, f32, u64)]) {
        let t = std::time::Instant::now();
        let trees: Vec<_> = falling
            .iter()
            .filter_map(|&(id, stump, age)| Some((self.handles.get(&id)?.rb, stump, age)))
            .flat_map(|(rb, stump, age)| self.pw.bodies[rb].colliders().iter().map(move |&c| (c, stump, age)).collect::<Vec<_>>())
            .collect();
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
        let count = if self.spin.is_some() { spin::slices(&self.pw, &self.handles) } else { 1 };
        // Keep the last tick's contacts even when one pass suffices.
        // Fracture can replace the colliders before impacts are queried.
        let mut reactions = (self.spin.is_some() && (count > 1 || self.track_impacts)).then(contacts::Reactions::default);

        self.pw.integration_parameters.dt = dt / count as f32;
        for _ in 0..count {
            if self.track_impacts {
                for h in self.handles.values_mut() {
                    if let Some(rb) = self.pw.bodies.get_mut(h.rb) {
                        h.prepare_contact(rb, self.spin.is_some());
                    }
                }
            }
            if let Some(spin) = &mut self.spin {
                let params = &self.pw.integration_parameters;
                for (&id, h) in &self.handles {
                    let rb = &mut self.pw.bodies[h.rb];
                    let n = params.num_solver_iterations + rb.additional_solver_iterations();
                    let fixed_axis = self.mechanisms.get(&id).is_some_and(|m| m.world_axis.is_some());
                    spin.begin(h.rb, rb, params.dt, n, fixed_axis);
                }
            }
            if !self.resting.is_empty() || (world.is_some() && (!trees.is_empty() || !self.mechanisms.is_empty())) {
                self.pw.step_with_events(&Contacts { world, trees: &trees, mechanisms: &self.mechanisms }, &());
                for c in self.resting.drain(..) {
                    if let Some(col) = self.pw.colliders.get_mut(c) {
                        col.set_active_hooks(col.active_hooks() - ActiveHooks::FILTER_CONTACT_PAIRS);
                    }
                }
            } else {
                self.pw.step();
            }
            if let Some(spin) = &mut self.spin {
                spin.end(&mut self.pw.bodies);
            }
            if let Some(total) = &mut reactions {
                if self.track_impacts {
                    for hit in self.step_impacts() {
                        total.hit(hit);
                    }
                }
                if count > 1 {
                    for (&id, &(h, ..)) in &self.joints {
                        if let Some(j) = self.pw.impulse_joints.get(h) {
                            *total.impulses.entry(id).or_default() += self.joint_impulse(j);
                        }
                    }
                }
            }
        }
        self.pw.integration_parameters.dt = dt;
        self.reactions = reactions;

        for (h, f, m) in self.controls.drain(..).rev() {
            if let Some(rb) = self.pw.bodies.get_mut(h) {
                rb.reset_forces(false);
                rb.reset_torques(false);
                rb.add_force(f, false);
                rb.add_torque(m, false);
            }
        }
        self.stats.last_step_us = t.elapsed().as_micros() as u64;
        self.stats.max_step_us = self.stats.max_step_us.max(self.stats.last_step_us);
    }

    /// Rapier's joints follow `joints` (sorted by id): new ones are made,
    /// cut ones removed, and one whose body was built again or whose end
    /// moved to another part is tied again.
    pub(crate) fn sync_joints(&mut self, joints: &[crate::joint::Joint], bodies: &[VoxelBody]) {
        use crate::joint::End;
        let mut topology_changed = false;
        if self.built_motion != self.motion {
            // A rule change can coincide with cutting the last joint.
            // Restore the free body's solver, drag and sleep settings
            // even when there are no replacement joints to insert.
            topology_changed = self.motion >= JointMotion::Suspended && !self.joints.is_empty();
            self.built_motion = self.motion;
            for (h, ..) in std::mem::take(&mut self.joints).into_values() {
                self.pw.remove_impulse_joint(h);
            }
        }
        if joints.is_empty() && self.joints.is_empty() && !topology_changed {
            return;
        }
        let gone: Vec<u64> = self.joints.keys().filter(|id| joints.binary_search_by_key(id, |j| &j.id).is_err()).copied().collect();
        topology_changed |= !gone.is_empty();
        for id in gone {
            let (h, ..) = self.joints.remove(&id).unwrap();
            self.pw.remove_impulse_joint(h);
        }
        let cm = cell_m();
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
            if self.motion >= JointMotion::Suspended && whole && j.kind == crate::joint::JointKind::Rope {
                self.rope_friction(ends, j);
            }
            let rbs = [ends[0].0, ends[1].0];
            if let Some((h, was, made)) = self.joints.get_mut(&j.id) {
                let same = |a: &crate::joint::Joint, b: &crate::joint::Joint| (a.ends, a.length, a.kind, a.drive) == (b.ends, b.length, b.kind, b.drive);
                if whole && *was == rbs && same(made, j) && self.pw.impulse_joints.get(*h).is_some() {
                    if self.motion >= JointMotion::Coupled && j.kind == crate::joint::JointKind::Ball && made.load != j.load {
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
        // Rule 8. A heavy weight on a chain of light links pulled every
        // second joint open: the solver's few iterations do not carry a load
        // through many joints. What is jointed gets more of them.
        if self.stiff_joints && topology_changed {
            let jointed: BTreeSet<_> = joints
                .iter()
                .flat_map(|j| j.ends)
                .filter_map(|end| match end {
                    End::Body { id, .. } => Some(id),
                    _ => None,
                })
                .collect();
            let suspended = if self.motion >= JointMotion::Coupled { crate::joint::suspended(joints) } else { BTreeSet::new() };
            let old = std::mem::take(&mut self.mechanisms);
            if self.motion >= JointMotion::Guided {
                self.mechanisms = Mechanism::collect(joints, bodies, self.motion >= JointMotion::Suspended);
            }
            for (&id, h) in &mut self.handles {
                let more = if jointed.contains(&id) { JOINT_ITERATIONS } else { 0 };
                let machine = self.mechanisms.get(&id);
                if machine.is_some() || old.contains_key(&id) {
                    Mechanism::configure(&mut self.pw, h, machine);
                }
                let Some(rb) = self.pw.bodies.get_mut(h.rb) else { continue };
                if rb.additional_solver_iterations() != more {
                    rb.set_additional_solver_iterations(more);
                }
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
        if length <= f32::EPSILON || length + self.pw.integration_parameters.allowed_linear_error() < j.length * cell_m() {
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
        let radius = pcell_m() * 0.5;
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
            JointKind::Rope => RopeJointBuilder::new(j.length * cell_m()).build().into(),
            JointKind::Ball => SphericalJointBuilder::new().build().into(),
            JointKind::Hinge => RevoluteJointBuilder::new(Vector::X).build().into(),
            JointKind::Weld => FixedJointBuilder::new().build().into(),
            JointKind::Slider => {
                let d = j.length * cell_m();
                PrismaticJointBuilder::new(Vec3::X).limits([-d, d]).build().into()
            }
            JointKind::Spring => {
                let Drive::Elastic { stiffness, damping } = j.drive else { unreachable!("a spring needs elasticity") };
                SpringJointBuilder::new(j.length * cell_m(), stiffness, damping).build().into()
            }
        };
        match j.kind {
            JointKind::Hinge if self.motion < JointMotion::Coupled => {
                data.set_local_axis1(j.frames[0] * j.axis).set_local_axis2(j.frames[1] * j.axis);
                data.set_local_anchor1(p1).set_local_anchor2(p2);
            }
            JointKind::Hinge | JointKind::Slider => {
                // Use the same transverse axes on both ends, including
                // when an already rotated body is fitted to a rail.
                let frame = glam::Quat::from_rotation_arc(Vec3::X, j.axis);
                data.set_local_frame1(Pose::from_parts(p1, j.frames[0] * frame)).set_local_frame2(Pose::from_parts(p2, j.frames[1] * frame));
                let axis = if j.kind == JointKind::Hinge { JointAxis::AngX } else { JointAxis::LinX };
                match j.drive {
                    Drive::Free => {}
                    Drive::Motor { speed, limit } => {
                        data.set_motor_velocity(axis, speed, 60.0).set_motor_max_force(axis, limit);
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
        // Rule 8. What a joint holds together does not also push itself
        // apart: a ring through a ring, a pin in its socket overlap as
        // colliders of 10 cm blocks. (What hangs on a rope can still hit
        // what it hangs from.)
        if self.stiff_joints && !matches!(j.kind, JointKind::Rope | JointKind::Spring) {
            data.set_contacts_enabled(false);
        }
        // A ball and socket can rotate in every direction but their
        // surfaces rub. Solve the resistance in the joint, against relative
        // motion, so both bodies get equal and opposite torques.
        if self.motion >= JointMotion::Coupled && j.kind == JointKind::Ball {
            Self::bearing(&mut data, j.load);
        }
        data
    }

    /// What a joint carried in the last step along the directions it locks
    /// and limits, N s (the solver keeps the impulse of one of its substeps).
    fn joint_impulse(&self, ij: &ImpulseJoint) -> f32 {
        // (what is jointed is solved in more substeps under rule 8)
        let more = if self.stiff_joints { JOINT_ITERATIONS } else { 0 };
        let substeps = (self.pw.integration_parameters.num_solver_iterations + more) as f32;
        (0..3)
            .map(|k| ij.impulses[k] * ij.impulses[k] + ij.data.limits[k].impulse * ij.data.limits[k].impulse + ij.data.motors[k].impulse.powi(2))
            .sum::<f32>()
            .sqrt()
            * substeps
    }
    /// The joints that carried more than their strength: in the last step,
    /// or under rule 8 on average over [`SNAP_SECONDS`]. (Solved stiffly, a
    /// line that comes taut stops its load in one step, a shock no rope
    /// takes that fast: it gives a little and spreads it.)
    pub(crate) fn torn_joints(&self, joints: &mut [crate::joint::Joint]) -> Vec<u64> {
        let dt = crate::sim::DT as f32;
        let mut torn = vec![];
        for j in joints.iter_mut().filter(|j| {
            self.motion >= JointMotion::Guided || j.strength > 0.0 || (self.motion >= JointMotion::Coupled && j.kind == crate::joint::JointKind::Ball)
        }) {
            let Some(ij) = self.joints.get(&j.id).and_then(|(h, ..)| self.pw.impulse_joints.get(*h)) else { continue };
            let mut load = self.reactions.as_ref().and_then(|r| r.impulses.get(&j.id)).copied().unwrap_or_else(|| self.joint_impulse(ij)) / dt;
            if self.stiff_joints {
                load = j.load + (load - j.load) * (dt / SNAP_SECONDS);
                j.load = load;
            }
            if j.strength > 0.0 && load > j.strength {
                torn.push(j.id);
            }
        }
        torn
    }

    /// Change the velocity of body `id` by `dv` (m/s) at its centre of mass.
    pub(crate) fn kick(&mut self, id: u64, dv: Vec3) {
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        rb.set_linvel(rb.linvel() + dv, true);
    }

    /// Copy poses, velocities and sleep state back into the engine bodies.
    pub fn read_back(&self, bodies: &mut [VoxelBody]) {
        for b in bodies.iter_mut() {
            let Some(h) = self.handles.get(&b.id) else { continue };
            let rb = &self.pw.bodies[h.rb];
            b.prev_pos = b.pos;
            b.prev_rot = b.rot;
            let pose = rb.position();
            b.pos = pose.translation / cell_m();
            b.origin_m = pose.translation;
            b.rot = pose.rotation;
            b.linvel = rb.linvel();
            b.angvel = rb.angvel();
            b.sleeping = rb.is_sleeping();
        }
    }

    /// Every mirrored chunk reflects the world's current revision.
    pub fn terrain_in_sync(&self, world: &World) -> bool {
        self.chunks.iter().all(|(&(x, y, z), &r)| world.chunk(IVec3::new(x, y, z)).is_none_or(|ch| ch.revision == r))
    }

    /// Ray against a body's Rapier collider (world cells in, t in cells).
    pub fn cast_ray_body(&self, id: u64, o: Vec3, d: Vec3, max_t: f32) -> Option<f32> {
        let h = self.handles.get(&id)?;
        let rb = &self.pw.bodies[h.rb];
        let ray = Ray::new(o * cell_m(), d);
        // the collider sits at the body origin; use the body pose so the query is
        // valid even before the next step propagates a teleport
        let hit = |c: &ColliderHandle| {
            let col = &self.pw.colliders[*c];
            let pose = col.position_wrt_parent().map_or(*rb.position(), |local| *rb.position() * *local);
            col.shape().cast_ray(&pose, &ray, max_t * cell_m(), true)
        };
        rb.colliders().iter().filter_map(hit).min_by(f32::total_cmp).map(|t| t / cell_m())
    }

    /// First body (by id) whose collider overlaps the box [`min`, `max`]
    /// (world cells), e.g. the walking player.
    pub fn body_in_box(&self, min: Vec3, max: Vec3) -> Option<u64> {
        let cm = cell_m();
        let (lo, hi) = (min * cm, max * cm);
        let shape = rapier3d::parry::shape::Cuboid::new((hi - lo) * 0.5);
        let pose = Pose::from_translation((lo + hi) * 0.5);
        let aabb = rapier3d::parry::bounding_volume::Aabb::new(lo, hi);
        for (&id, h) in &self.handles {
            let Some(rb) = self.pw.bodies.get(h.rb) else { continue };
            let hit = rb.colliders().iter().map(|&c| &self.pw.colliders[c]).any(|col| {
                col.compute_aabb().intersects(&aabb)
                    && rapier3d::parry::query::intersection_test(&pose, &shape, col.position(), col.shape()).is_ok_and(|r| r.intersecting)
            });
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
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let point = at * cell_m();
        let along = rb.velocity_at_point(point).dot(dir);
        let mass = if self.motion >= JointMotion::Coupled { Self::point_inverse_mass(rb, point, dir).recip() } else { rb.mass() };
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
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        if !force.is_finite() || force <= 0.0 || !at.is_finite() || !target.is_finite() {
            return;
        }
        let dt = crate::sim::DT as f32;
        let point = at * cell_m();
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
        let want = ((target * cell_m() - point) / 0.15).clamp_length_max(8.0);
        let dv = want - rb.velocity_at_point(point);
        let accel = dv / dt - self.pw.gravity - (mass.effective_world_inv_inertia * couple).cross(arm);
        let f = (k.inverse() * accel).clamp_length_max(force);
        let torque = arm.cross(f) + couple;
        if f.is_finite() && torque.is_finite() {
            self.controls.push((h.rb, f, torque));
        }
    }

    pub(crate) fn pull_legacy(&mut self, id: u64, at: Vec3, target: Vec3, force: f32) {
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        if !force.is_finite() || force <= 0.0 {
            return;
        }
        let point = at * cell_m();
        let want = ((target * cell_m() - point) / 0.15).clamp_length_max(8.0);
        let j = ((want - rb.velocity_at_point(point)) * rb.mass()).clamp_length_max(force * crate::sim::DT as f32);
        if j.is_finite() && j.length_squared() > 0.0 {
            rb.apply_impulse_at_point(j, point, true);
        }
    }

    /// The player holds body `id` with its centre of mass at `target` (global
    /// cells): a velocity towards the target, reached with at most
    /// [`HOLD_FORCE_N`] (plus its weight, up to [`HOLD_MAX_KG`]), and its spin
    /// damped. Heavier bodies are only dragged.
    pub fn hold(&mut self, id: u64, target: Vec3) {
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let dt = crate::sim::DT as f32;
        let m = rb.mass();
        let com = rb.center_of_mass();
        if self.motion >= JointMotion::Coupled {
            let limit = HOLD_FORCE_N + m.min(HOLD_MAX_KG) * self.pw.gravity.length();
            self.pull(id, com / cell_m(), target, limit);
            return;
        }
        let to = target * cell_m() - com;
        // close the gap in about 0.1 s, never faster than 7 m/s
        let want = (to / 0.1).clamp_length_max(7.0);
        let v = rb.linvel();
        let lift = m.min(HOLD_MAX_KG) * GRAVITY_MS2 * dt;
        let mut j = (want - v) * m + Vec3::Y * lift;
        j = j.clamp_length_max(HOLD_FORCE_N * dt + lift);
        rb.apply_impulse(j, true);
        if m <= HOLD_MAX_KG {
            let w = rb.angvel();
            rb.set_angvel(w * 0.8, true);
        }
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
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let arm = hand * cell_m() - rb.center_of_mass();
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
        let Some(h) = self.handles.get(&id) else { return };
        let Some(rb) = self.pw.bodies.get_mut(h.rb) else { return };
        let along = rb.linvel().dot(dir);
        let need = (speed - along).max(0.0) * rb.mass();
        let j = need.min(THROW_IMPULSE_NS);
        if j > 0.0 {
            rb.apply_impulse(dir * j, true);
        }
    }

    /// A blast at `at` (global cells) throws every body whose centre of mass
    /// is within `reach` cells away from it, at up to `speed` m/s at the
    /// centre falling off linearly to zero at the reach, with a little spin
    /// from where the push lands on the body.
    pub fn blast(&mut self, at: Vec3, reach: f32, speed: f32) {
        let centre = at * cell_m();
        let reach_m = reach * cell_m();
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
            let j = dir * v * rb.mass();
            rb.apply_impulse_at_point(j, point, true);
        }
    }

    /// Bodies whose centre of mass sank into solid ground. The terrain
    /// collider mirrors only the exposed skin, and a thin chip can slip
    /// through it: it would fall out of the world, or sink again at once.
    /// Such a body comes up to the first open pcell above and is laid to
    /// rest there; a touch or an edit wakes it as usual. Returns how many.
    pub fn surface_buried(&mut self, world: &World, bodies: &mut [VoxelBody]) -> u32 {
        let (r, soft) = (crate::res(), self.soft_leaves);
        let mut lifted = 0;
        for b in bodies.iter_mut() {
            if b.sleeping {
                continue;
            }
            let Some(h) = self.handles.get(&b.id) else { continue };
            let com = b.com_world();
            let q = com.floor().as_ivec3().div_euclid(IVec3::splat(r));
            if !self.mirrors(q * r) || !psolid(world, q, r, soft) {
                continue;
            }
            let Some(up) = (1..64).find(|&k| !psolid(world, q + IVec3::Y * k, r, soft)) else { continue };
            // the centre ends half a pcell into the open
            b.pos.y += ((q.y + up) * r) as f32 + 0.5 * r as f32 - com.y;
            b.prev_pos = b.pos;
            b.linvel = Vec3::ZERO;
            b.angvel = Vec3::ZERO;
            b.sleeping = true;
            let rb = &mut self.pw.bodies[h.rb];
            rb.set_position(Pose::from_parts(b.pos * cell_m(), b.rot), false);
            rb.set_linvel(Vec3::ZERO, false);
            rb.set_angvel(Vec3::ZERO, false);
            rb.sleep();
            lifted += 1;
        }
        lifted
    }

    /// Is this cell's brick mirrored into the terrain collider?
    pub fn mirrors(&self, p: IVec3) -> bool {
        self.bricks.contains(&key(p.div_euclid(IVec3::splat(BRICK * crate::res()))))
    }

    /// Terrain collider occupancy at a cell (tests / debug view).
    pub fn terrain_has(&self, p: IVec3) -> bool {
        let vox = self.pw.colliders[self.terrain].shape().as_voxels().expect("voxels");
        vox.voxel_state(p.div_euclid(IVec3::splat(crate::res()))).is_some_and(|s| !s.is_empty())
    }

    /// Set a body's pose directly (tests: rotate a body in place).
    pub fn teleport(&mut self, b: &VoxelBody) {
        if let Some(h) = self.handles.get(&b.id) {
            self.pw.bodies[h.rb].set_position(Pose::from_parts(b.pos * cell_m(), b.rot), true);
        }
    }

    pub fn set_gravity(&mut self, g: Vec3) {
        self.pw.gravity = g;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::density;
    use crate::material::ids::*;
    use crate::sim::{Command, Sim};
    use crate::world::{EditShape, MaterialId};
    use glam::Quat;
    use std::collections::HashMap;

    /// 3×2×2 chunks with a stone floor at y 0..4.
    fn world() -> World {
        let mut w = World::new();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..3 {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        w.apply_edit(1, EditShape::Box { min: IVec3::new(0, 0, 0), max: IVec3::new(96, 4, 64) }, STONE);
        w
    }

    fn total(sim: &Sim) -> HashMap<MaterialId, u64> {
        let mut t = sim.world.material_counts();
        for (m, n) in sim.body_material_counts() {
            *t.entry(m).or_insert(0) += n;
        }
        t
    }

    /// Cutting both posts drops the deck as one rigid body; it lands on the floor,
    /// comes to rest and every material balances exactly, with Rapier.
    #[test]
    fn simple_pieces_fall_into_a_few_boxes_and_tangled_ones_do_not() {
        let cells = |b: &[(IVec3, IVec3)]| -> Vec<IVec3> {
            let mut out = vec![];
            for &(lo, hi) in b {
                for z in lo.z..=hi.z {
                    for y in lo.y..=hi.y {
                        for x in lo.x..=hi.x {
                            out.push(IVec3::new(x, y, z));
                        }
                    }
                }
            }
            out
        };
        let covers = |keys: &[IVec3]| {
            let b = boxes(keys).expect("simple");
            let mut got = cells(&b);
            let mut want = keys.to_vec();
            got.sort_by_key(|k| (k.z, k.y, k.x));
            want.sort_by_key(|k| (k.z, k.y, k.x));
            assert_eq!(got, want, "the boxes cover the cells, each once");
            b.len()
        };
        assert_eq!(covers(&cells(&[(IVec3::ZERO, IVec3::new(3, 1, 2))])), 1);
        // an L and a T
        assert_eq!(covers(&cells(&[(IVec3::ZERO, IVec3::new(3, 0, 0)), (IVec3::new(0, 1, 0), IVec3::new(0, 2, 0))])), 2);
        assert_eq!(covers(&cells(&[(IVec3::ZERO, IVec3::new(4, 0, 0)), (IVec3::new(2, 1, 0), IVec3::new(2, 3, 0))])), 2);
        // a checkerboard, and something large
        let checker: Vec<IVec3> = (0..27).map(|i| IVec3::new(i % 3, (i / 3) % 3, i / 9)).filter(|c| (c.x + c.y + c.z) % 2 == 0).collect();
        assert!(boxes(&checker).is_none());
        assert!(boxes(&cells(&[(IVec3::ZERO, IVec3::splat(4))])).is_none());
        assert!(boxes(&[]).is_none());
    }

    /// A slack cord cannot slow a free pair. Once it carries tension,
    /// bending dissipates energy without a net force or a net torque.
    #[test]
    fn rope_resistance_preserves_the_momenta_of_a_free_pair() {
        let mut sim = Sim::new(world());
        let ids = [20, 40].map(|x| {
            let cells = [IVec3::new(x, 25, 15), IVec3::new(x, 26, 15)].map(|c| (c, STONE));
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
            (handle, body.mass.com * cell_m())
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

    /// Rubble collides as boxes under rule 7: it lands, piles up and sleeps
    /// on the ground like the grids of cells of rule 6 do, and a ray finds
    /// every part of an L.
    #[test]
    fn rubble_of_boxes_piles_up_and_comes_to_rest() {
        for rule in [6, crate::sim::SUPPORT_REV] {
            let mut w = World::with_chunks(IVec3::new(2, 2, 2));
            w.apply_edit(1, EditShape::Box { min: IVec3::ZERO, max: IVec3::new(64, 4, 64) }, STONE);
            let mut sim = Sim::new(w);
            sim.support_rev = rule;
            for i in 0..60 {
                let at = IVec3::new(20 + (i % 5) * 3, 8 + (i / 25) * 4, 20 + ((i / 5) % 5) * 3);
                let mut cells = vec![(at, PLANKS), (at + IVec3::X, PLANKS)];
                if i % 2 == 0 {
                    cells.push((at + IVec3::Y, PLANKS));
                }
                sim.spawn_body(VoxelBody::from_world_cells(0, &cells));
            }
            sim.step();
            let h = &sim.rigid.handles[&1];
            assert_eq!(h.boxed, rule >= 7);
            assert_eq!(sim.rigid.pw.bodies[h.rb].colliders().len(), if rule >= 7 { 2 } else { 1 });
            // the upright cell of the first L, from above
            let t = sim.rigid.cast_ray_body(1, sim.bodies[0].pos + Vec3::new(0.5, 6.0, 0.5), -Vec3::Y, 20.0).expect("hit");
            assert!((t - 4.0).abs() < 0.2, "rule {rule}: {t}");
            for _ in 0..600 {
                sim.step();
            }
            assert_eq!(sim.bodies.len(), 60, "rule {rule}");
            assert!(sim.bodies.iter().all(|b| b.sleeping), "rule {rule}: {} awake", sim.bodies.iter().filter(|b| !b.sleeping).count());
            assert!(sim.bodies.iter().all(|b| b.com_world().y > 4.0 && b.com_world().y < 12.0), "rule {rule}");
        }
    }

    #[test]
    fn cut_deck_falls_rests_and_balances() {
        let mut sim = Sim::new(world());
        let edits = [
            (EditShape::Box { min: IVec3::new(10, 4, 10), max: IVec3::new(12, 20, 12) }, LOG),
            (EditShape::Box { min: IVec3::new(40, 4, 10), max: IVec3::new(42, 20, 12) }, LOG),
            (EditShape::Box { min: IVec3::new(8, 20, 8), max: IVec3::new(44, 22, 14) }, PLANKS),
        ];
        for (i, (shape, material)) in edits.into_iter().enumerate() {
            sim.submit(Command::Edit { op_id: 10 + i as u64, shape, material });
        }
        sim.step();
        let before = total(&sim);
        // cut at floor level: no stubs remain, the deck lands on the floor
        let cut = |x| EditShape::Box { min: IVec3::new(x, 4, 10), max: IVec3::new(x + 2, 5, 12) };
        sim.submit(Command::Edit { op_id: 20, shape: cut(10), material: AIR });
        sim.step();
        assert!(sim.bodies.is_empty(), "one post still holds the deck");
        sim.submit(Command::Edit { op_id: 21, shape: cut(40), material: AIR });
        // found in the cut's tick, out of the world a few ticks later (a
        // big part: see sim::PUBLISH_DELAY)
        for _ in 0..2 + crate::sim::PUBLISH_DELAY {
            sim.step();
        }
        assert_eq!(sim.bodies.len(), 1, "deck + post stubs = one body");
        let mut dug = HashMap::new();
        dug.insert(LOG, 8u64);
        for _ in 0..600 {
            sim.step();
            assert!(sim.rigid.terrain_in_sync(&sim.world));
        }
        let b = &sim.bodies[0];
        assert!(b.sleeping, "body should come to rest (v = {})", b.linvel);
        // lowest point of the body sits on the floor top (y = 4 cells), within a few mm
        let low = b
            .solid_cells()
            .map(|(c, _)| {
                (0..8).map(|i| b.to_world(c.as_vec3() + Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32)).y).fold(f32::MAX, f32::min)
            })
            .fold(f32::MAX, f32::min);
        assert!((low - 4.0).abs() < 0.1, "resting height {low}");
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
        for x in 0..7 {
            cells.push((IVec3::new(x, 0, 0), crate::material::ids::BRICK));
        }
        for y in 1..5 {
            cells.push((IVec3::new(0, y, 0), crate::material::ids::BRICK));
        }
        for z in 1..3 {
            cells.push((IVec3::new(0, 0, z), crate::material::ids::BRICK));
        }
        let mut ph = Physics::new();
        ph.set_gravity(Vec3::ZERO);
        let mut b = crate::body::VoxelBody::from_local(1, IVec3::new(7, 5, 3), &cells, Vec3::new(50.0, 50.0, 50.0), Quat::IDENTITY);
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
            let centre = b.to_world(Vec3::new(3.5, 2.5, 1.5));
            for _ in 0..400 {
                let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5).normalize();
                let o = centre - d * 30.0 + Vec3::new(rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5) * 6.0;
                let drawn = b.raycast(o, d, 100.0).map(|h| h.t);
                let coll = ph.cast_ray_body(1, o, d, 100.0);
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
        assert!(worst <= 1.0, "max deviation {worst} cells");
        assert!(worst <= 0.01, "max deviation {worst} cells (expected exact agreement)");
    }

    /// 100 small edits right next to a resting body — after every
    /// physics step the terrain collider reflects the accepted revision.
    #[test]
    fn collider_tracks_edits() {
        let mut sim = Sim::new(world());
        let cells: Vec<(IVec3, MaterialId)> = (0..6).flat_map(|x| (0..6).map(move |z| (IVec3::new(x, 0, z), PLANKS))).collect();
        sim.spawn_body(crate::body::VoxelBody::from_local(0, IVec3::new(6, 1, 6), &cells, Vec3::new(40.0, 4.0, 30.0), Quat::IDENTITY));
        let mut rng = crate::rng::Rng::new(9);
        let mut checked = 0;
        for i in 0..100 {
            let p = IVec3::new(rng.range_i32(30, 56), rng.range_i32(1, 6), rng.range_i32(20, 46));
            let material = if i % 3 == 0 { STONE } else { AIR };
            sim.submit(Command::Edit { op_id: 100 + i, shape: EditShape::Cell(p), material });
            sim.step();
            assert!(sim.rigid.terrain_in_sync(&sim.world), "edit {i}");
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let q = p + IVec3::new(dx, dy, dz);
                        if sim.rigid.mirrors(q) {
                            assert_eq!(sim.rigid.terrain_has(q), exposed(&sim.world, q, true), "edit {i} cell {q}");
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
        let cells: Vec<(IVec3, MaterialId)> = (0..24).map(|x| (IVec3::new(x, 0, 0), if x < 12 { PLANKS } else { STONE })).collect();
        let mut b = crate::body::VoxelBody::from_local(0, IVec3::new(24, 1, 1), &cells, Vec3::new(30.0, 40.0, 30.0), Quat::IDENTITY);
        b.linvel = Vec3::new(0.5, 0.2, 0.0);
        b.angvel = Vec3::new(0.0, 0.0, 2.0);
        sim.spawn_body(b);
        for _ in 0..10 {
            sim.step();
        }
        let body = sim.bodies[0].clone();
        let motion = body.motion();
        // the dig takes the cell at local x = 15 wherever the body is now
        let target = body.to_world(Vec3::new(15.5, 0.5, 0.5)).floor().as_ivec3();
        let p_ref: Vec3 = body
            .solid_cells()
            .filter(|(c, _)| body.to_world(c.as_vec3() + Vec3::splat(0.5)).floor().as_ivec3() != target)
            .map(|(c, m)| motion.at(body.to_world(c.as_vec3() + Vec3::splat(0.5))) * density(m) * 0.001)
            .sum();
        sim.submit(Command::Edit { op_id: 50, shape: EditShape::Cell(target), material: AIR });
        sim.step();
        assert_eq!(sim.bodies.len(), 2, "dig splits the bar");
        assert_eq!(sim.counters.body_splits, 1);
        let p: Vec3 = sim.bodies.iter().map(|q| q.linvel * q.mass.mass_kg).sum();
        let err = (p - p_ref).length() / p_ref.length();
        assert!(err <= 0.01, "momentum {p} vs {p_ref} ({:.3} %)", err * 100.0);
    }

    /// Stone block of `n` chunks with air rooms (cells); water is added by the caller.
    fn rock(n: IVec3, rooms: &[(IVec3, IVec3)]) -> World {
        let mut w = World::new();
        for z in 0..n.z {
            for y in 0..n.y {
                for x in 0..n.x {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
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
        let mut sim = Sim::new(world());
        sim.spawn_body(board(0, IVec3::new(20, 10, 20), Vec3::new(40.0, 4.5, 20.0)));
        for _ in 0..90 {
            sim.step();
        }
        let (lo, hi) = sim.bodies[0].world_aabb();
        assert!((lo.y - 4.0).abs() < 0.3, "board rests on the floor, bottom at {}", lo.y);
        let dt = 1.0 / 60.0;
        // walk into its side
        let mut pl = crate::player::Player::new(Vec3::new(20.0, 4.0, 30.0));
        for _ in 0..120 {
            sim.player_step(&mut pl, Vec3::new(40.0, 0.0, 0.0), false, dt);
            sim.step();
        }
        let reach = pl.pos.x + crate::player::HALF_W;
        println!("player stopped with its front at x {reach:.2}, board side at {:.2}", lo.x);
        assert!(reach <= lo.x + 0.3 && reach > lo.x - 1.5, "front {reach}, board {}", lo.x);
        // drop onto its top
        let mut pl = crate::player::Player::new(Vec3::new(50.0, 30.0, 30.0));
        for _ in 0..120 {
            sim.player_step(&mut pl, Vec3::ZERO, false, dt);
            sim.step();
        }
        println!("player feet at y {:.2}, board top at {:.2}", pl.pos.y, hi.y);
        assert!(pl.on_ground && (pl.pos.y - hi.y).abs() < 0.5, "feet {} top {}", pl.pos.y, hi.y);
    }

    /// Walking into a loose board shoves it along; a much heavier block only
    /// creeps, since a push is capped at PUSH_FORCE_N.
    #[test]
    fn player_pushes_a_body() {
        let dt = 1.0 / 60.0;
        let shove = |d: IVec3| {
            let mut sim = Sim::new(world());
            sim.spawn_body(board(0, d, Vec3::new(40.0, 4.5, 20.0)));
            for _ in 0..90 {
                sim.step();
            }
            let x0 = sim.bodies[0].world_aabb().0.x;
            let mut pl = crate::player::Player::new(Vec3::new(30.0, 4.0, 20.0 + d.z as f32 * 0.5));
            let wish = Vec3::new(40.0, 0.0, 0.0);
            let mut pushes = 0;
            for _ in 0..120 {
                sim.player_step(&mut pl, wish, false, dt);
                if let Some(p) = sim.push_contact(&pl, wish) {
                    sim.submit(p);
                    pushes += 1;
                }
                sim.step();
            }
            (sim.bodies[0].world_aabb().0.x - x0, pushes)
        };
        let (light, n) = shove(IVec3::new(6, 4, 6));
        let (heavy, m) = shove(IVec3::new(16, 16, 16));
        println!("light board moved {light:.1} cells after {n} pushes, heavy block {heavy:.1} after {m}");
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
            let id = sim.spawn_body(board(0, d, Vec3::new(40.0, 4.5, 20.0)));
            for _ in 0..60 {
                sim.step();
            }
            let start = sim.bodies[0].com_world();
            let target = start + Vec3::new(6.0, 15.0, 0.0);
            for _ in 0..120 {
                sim.submit(Command::Hold { body: id, target });
                sim.step();
            }
            (sim, id, start, target)
        };
        let (mut sim, id, _, target) = carry(IVec3::new(4, 2, 4));
        let b = &sim.bodies[0];
        println!("light: {:.1} kg, {:.2} cells from the hand, {:.2} m/s", b.mass.mass_kg, b.com_world().distance(target), b.linvel.length());
        assert!(b.com_world().distance(target) < 1.5, "held at the hand: {} vs {target}", b.com_world());
        assert!(b.linvel.length() < 0.5 && b.angvel.length() < 1.0, "held calmly: {} {}", b.linvel, b.angvel);
        let dir = Vec3::new(0.6, 0.0, 0.8);
        sim.submit(Command::Throw { body: id, dir, speed: 12.0 });
        sim.step();
        let v = sim.bodies[0].linvel.dot(dir);
        assert!(v > 5.5, "thrown: {v} m/s");
        let (sim, _, start, _) = carry(IVec3::new(16, 16, 16));
        let b = &sim.bodies[0];
        println!("heavy: {:.0} kg, rose {:.2} cells", b.mass.mass_kg, b.com_world().y - start.y);
        assert!(b.mass.mass_kg > HOLD_MAX_KG && b.com_world().y - start.y < 1.0, "too heavy to lift: {}", b.com_world() - start);
    }

    /// A plank board (dims in cells) at `pos`.
    fn board(id: u64, d: IVec3, pos: Vec3) -> VoxelBody {
        let cells: Vec<(IVec3, MaterialId)> = (0..d.x * d.y * d.z).map(|i| (IVec3::new(i % d.x, (i / d.x) % d.y, i / (d.x * d.y)), PLANKS)).collect();
        VoxelBody::from_local(id, d, &cells, pos, Quat::IDENTITY)
    }

    /// A 600 kg/m³ board in a deep still pool settles with ~60 % of
    /// its volume under water (±10 points), both by the force balance and by
    /// where its bottom ends up relative to the surface.
    #[test]
    fn archimedes_board_floats_at_sixty_percent() {
        let room = (IVec3::new(16, 8, 16), IVec3::new(80, 60, 80));
        let mut w = rock(IVec3::new(3, 2, 3), &[room]);
        let surface = 40;
        w.apply_edit(1 << 41, EditShape::Box { min: room.0, max: IVec3::new(80, surface, 80) }, WATER);
        let mut sim = Sim::new(w);
        let d = IVec3::new(8, 3, 8);
        sim.spawn_body(board(0, d, Vec3::new(44.0, 43.0, 44.0)));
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
        let room = (IVec3::new(4, 8, 40), IVec3::new(92, 48, 56));
        let mut w = rock(IVec3::new(3, 2, 3), &[room]);
        w.apply_edit(1 << 41, EditShape::Box { min: room.0, max: IVec3::new(92, 14, 56) }, WATER);
        let mut sim = Sim::new(w);
        if with_body {
            sim.spawn_body(board(0, IVec3::new(6, 2, 6), Vec3::new(36.0, 13.0, 45.0)));
        }
        if surge {
            sim.submit(Command::Edit { op_id: 1, shape: EditShape::Box { min: IVec3::new(4, 14, 40), max: IVec3::new(20, 40, 56) }, material: WATER });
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
        let water = sim.water.total;
        for i in 0..55 {
            sim.submit(Command::Row { body: id, throttle: 95, turn: if i > 39 { 70 } else { 0 }, brake: false });
            sim.step();
        }
        let boat = &sim.bodies[0];
        assert!(boat.pos.x > x + 8.0, "moved {} cells", boat.pos.x - x);
        assert!(boat.bow().z > 0.01, "right turn {:?}", boat.bow());
        let speed = boat.linvel.x;
        for _ in 0..24 {
            sim.submit(Command::Row { body: id, throttle: 100, turn: 0, brake: true });
            sim.step();
        }
        assert!(sim.bodies[0].linvel.x.abs() < speed * 0.25);
        assert_eq!(water, sim.water.total);
        assert!(sim.water.balanced());
    }

    #[test]
    fn dry_paddles_and_slack_lines_apply_no_force() {
        let mut sim = Sim::new(World::with_chunks(IVec3::splat(2)));
        let id = sim.spawn_body(board(0, IVec3::new(8, 2, 4), Vec3::splat(24.0)));
        for _ in 0..5 {
            sim.submit(Command::Row { body: id, throttle: 100, turn: 100, brake: false });
            sim.submit(Command::Tow { body: id, hand: Vec3::splat(28.0), length_m: 2.0 });
            sim.step();
        }
        assert_eq!(sim.bodies[0].linvel.x, 0.0);
        assert_eq!(sim.bodies[0].angvel.y, 0.0);
        sim.submit(Command::Tow { body: id, hand: Vec3::new(2.0, 24.0, 25.0), length_m: 0.6 });
        sim.step();
        assert!(sim.bodies[0].linvel.x < -0.05);
    }

    #[test]
    fn drag_is_symmetric_and_bounded_at_entry() {
        assert_eq!(drag_rate(Vec3::ZERO), WATER_DRAG);
        assert!(drag_rate(Vec3::X * 4.0) > drag_rate(-Vec3::X));
        assert_eq!(drag_rate(Vec3::X), drag_rate(-Vec3::X));
        assert_eq!(drag_rate(Vec3::Y * 100.0), WATER_DRAG + 3.0);
    }

    /// In still water the horizontal force stays ~0; with a current the
    /// first noticeable horizontal force points along the flow (+x).
    #[test]
    fn current_pushes_along_the_flow() {
        let weight = 6.0 * 2.0 * 6.0 * 0.001 * 600.0 * 9.81;
        let mut still = channel(false, true);
        let mut max_h: f32 = 0.0;
        for _ in 0..300 {
            still.step();
            let f = still.water_forces[0].force;
            max_h = max_h.max(f.x.hypot(f.z));
        }
        eprintln!("still water: max horizontal force {max_h:.4} N (weight {weight:.1} N)");
        assert!(max_h < 1e-3 * weight, "still water pushes sideways: {max_h} N");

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
    /// volume adds up at every tick.
    #[test]
    fn splash_takes_water_out_and_puts_it_back() {
        let room = (IVec3::new(4, 8, 40), IVec3::new(92, 48, 56));
        let mut w = rock(IVec3::new(3, 2, 3), &[room]);
        w.apply_edit(1 << 41, EditShape::Box { min: room.0, max: IVec3::new(92, 14, 56) }, WATER);
        let mut sim = Sim::new(w);
        sim.spawn_body(board(0, IVec3::new(6, 2, 6), Vec3::new(36.0, 40.0, 45.0)));
        let held = sim.water.held();
        let (mut most, mut launched) = (0, 0);
        for _ in 0..240 {
            let before = sim.water.flights.len();
            sim.step();
            assert!(sim.water.balanced(), "balance at tick {}", sim.tick);
            assert_eq!(sim.water.held(), held, "tick {}", sim.tick);
            most = most.max(sim.water.airborne());
            launched += sim.water.flights.len().saturating_sub(before);
        }
        eprintln!("splash: {launched} jets, at most {most} units ({:.1} L) in the air", most as f32 * 0.008 / 512.0 * 1000.0);
        assert!(most > 200, "a 2.6 m drop should throw water: {most} units");
        assert!(sim.water.flights.is_empty(), "all of it has landed");
        assert_eq!(sim.water.total, held);
    }

    /// Under rule 7 and before, the water evolves exactly the same with and
    /// without the board, and the board drifts with the current.
    #[test]
    fn water_ignores_board_and_board_drifts() {
        let mut a = channel(true, true);
        let mut b = channel(true, false);
        (a.support_rev, b.support_rev) = (7, 7);
        let x0 = a.bodies[0].world_aabb().0.x;
        for t in 0..900 {
            a.step();
            b.step();
            if t % 30 == 0 {
                assert_eq!(a.water.state_hash(), b.water.state_hash(), "tick {t}");
            }
        }
        assert_eq!(a.water.state_hash(), b.water.state_hash());
        assert_eq!(a.water.total, b.water.total);
        let dx = (a.bodies[0].world_aabb().0.x - x0) * cell_m();
        eprintln!("one-way coupling: board drifted {dx:.2} m in +x");
        assert!(dx > 0.3, "board should drift with the current, moved {dx} m");
    }

    /// Water held in `x0..` of the channel, litres.
    fn water_past(sim: &Sim, x0: i32) -> f32 {
        let mut units = 0u64;
        for x in x0 / 2..46 {
            for y in 4..24 {
                for z in 20..28 {
                    units += sim.water.vol(IVec3::new(x, y, z)) as u64;
                }
            }
        }
        units as f32 * 8.0 / 512.0
    }

    /// A heavy block that fills most of the channel: under rule 8 the surge
    /// backs up behind it and the step in the level leans on it, under
    /// rule 7 the water runs through as if it were not there.
    #[test]
    fn a_block_across_the_channel_holds_the_surge_back_and_is_leant_on() {
        let run = |rule: u8| {
            let mut sim = channel(true, false);
            sim.support_rev = rule;
            let cells: Vec<(IVec3, MaterialId)> = (0..4 * 20 * 16).map(|i| (IVec3::new(i % 4, (i / 4) % 20, i / 80), STONE)).collect();
            sim.spawn_body(VoxelBody::from_local(0, IVec3::new(4, 20, 16), &cells, Vec3::new(48.0, 8.0, 40.0), Quat::IDENTITY));
            let still = water_past(&sim, 52);
            let mut push = 0f32;
            for _ in 0..240 {
                sim.step();
                push = push.max(sim.water_forces[0].force.x);
            }
            assert!(sim.water.balanced());
            (push, water_past(&sim, 52) - still)
        };
        let (open, shut) = (run(7), run(8));
        eprintln!("block across the channel, rule 7: {open:?}, rule 8: {shut:?} (push N, litres of the surge past it after 4 s)");
        assert!(shut.1 < 0.6 * open.1, "less water got past: {} of {} L", shut.1, open.1);
        assert!(shut.0 > 1.5 * open.0.max(100.0), "the held water leans on it: {} N against {} N", shut.0, open.0);
    }

    /// A paddle wheel on an axle across the channel: the surge under it
    /// turns it the way the water runs.
    #[test]
    fn a_wheel_on_an_axle_turns_in_the_stream() {
        let mut sim = channel(true, false);
        let mut cells = vec![];
        for z in 0..12 {
            for a in -8..=8i32 {
                for b in -1..=1i32 {
                    cells.push((IVec3::new(a + 8, b + 8, z), PLANKS));
                    if a.abs() > 1 {
                        cells.push((IVec3::new(b + 8, a + 8, z), PLANKS));
                    }
                }
            }
        }
        // axle 0.8 m over the still water, a cell from the wall at z = 39
        sim.spawn_body(VoxelBody::from_local(0, IVec3::new(17, 17, 12), &cells, Vec3::new(52.0, 14.0, 41.0), Quat::IDENTITY));
        sim.submit(Command::Join {
            kind: crate::joint::JointKind::Hinge as u8,
            a: Vec3::new(60.5, 22.5, 39.5),
            b: Vec3::new(60.5, 22.5, 41.5),
            length: 0.0,
            axis: Vec3::Z,
            strength: 0.0,
        });
        let (mut turned, mut last) = (0f32, 0f32);
        for _ in 0..600 {
            sim.step();
            let arm = sim.bodies[0].rot * Vec3::X;
            let angle = arm.y.atan2(arm.x);
            let mut d = angle - last;
            d -= (d / std::f32::consts::TAU).round() * std::f32::consts::TAU;
            turned += d;
            last = angle;
        }
        assert_eq!(sim.joints.len(), 1, "the axle holds");
        let hub = sim.bodies[0].to_world(Vec3::new(8.5, 8.5, 0.5));
        eprintln!("wheel in the stream: turned {:.0} degrees, hub at {hub}", turned.to_degrees());
        assert!(hub.distance(Vec3::new(60.5, 22.5, 41.5)) < 1.5, "on its axle: {hub}");
        assert!(turned > std::f32::consts::FRAC_PI_6, "turned with the water: {} degrees", turned.to_degrees());
    }

    /// The current carries a player standing in it; still water does not.
    #[test]
    fn the_current_carries_a_player_and_still_water_does_not() {
        let dt = 1.0 / 60.0;
        let run = |surge: bool| {
            let mut sim = channel(surge, false);
            let mut pl = crate::player::Player::new(Vec3::new(44.0, 8.0, 48.0));
            for _ in 0..360 {
                sim.player_step(&mut pl, Vec3::ZERO, false, dt);
                sim.step();
            }
            pl.pos.x - 44.0
        };
        let (still, flowing) = (run(false), run(true));
        eprintln!("player in the channel: moved {still:.2} cells in still water, {flowing:.2} in the surge");
        assert!(still.abs() < 0.01 && flowing > 1.0, "still {still}, surge {flowing}");
    }

    #[test]
    fn flexible_crowns_clear_every_cell_and_keep_leaf_only_contacts() {
        use crate::material::ids::{LEAVES, LOG};
        for r in [1, 2, 4, 8] {
            let cells: Vec<_> = (0..2 * r * r * r)
                .map(|i| {
                    let q = IVec3::new(i / (r * r), i / r % r, i % r);
                    (q, if q.x < r { LOG } else { LEAVES })
                })
                .collect();
            let body = VoxelBody::from_world_cells(1, &cells);
            let mut removed = 0;
            let keys = body_run_pcells(&body, r, true, |_, n| removed += n);
            assert_eq!(removed as usize, cells.len());
            assert_eq!(keys, [IVec3::ZERO]);
            assert_eq!(body_grid_pcells(&body, r, false).len(), 2);
            let leaves = VoxelBody::from_world_cells(2, &cells[cells.len() / 2..]);
            assert_eq!(body_grid_pcells(&leaves, r, true), [IVec3::ZERO]);
        }
    }

    /// Collider cells counted off the body grid equal the generic count, and
    /// the y, z, x cell order equals sorting the cells.
    #[test]
    fn grid_pcells_match() {
        let mut rng = crate::rng::Rng::new(11);
        for (n, d) in [(400, IVec3::new(9, 13, 7)), (3000, IVec3::new(40, 6, 33)), (5, IVec3::new(3, 3, 3))] {
            let cells: Vec<(IVec3, MaterialId)> =
                (0..n).map(|_| (IVec3::new(rng.range_i32(0, d.x), rng.range_i32(0, d.y), rng.range_i32(0, d.z)), crate::material::ids::STONE)).collect();
            let b = VoxelBody::from_local(1, d, &cells, Vec3::ZERO, glam::Quat::IDENTITY);
            for r in [1, 2, 4, 8] {
                assert_eq!(body_grid_pcells(&b, r, false), body_pcells(b.solid_cells().map(|(c, _)| c), r), "res {r}");
            }
            let mut sorted: Vec<IVec3> = b.solid_cells().map(|(c, _)| c).collect();
            sorted.sort_by_key(|c| (c.y, c.z, c.x));
            assert_eq!(b.solid_cells_yzx().collect::<Vec<_>>(), sorted);
        }
    }
}
