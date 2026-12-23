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
//! * Colliders use 10 cm voxels, one per brick of the world ("pcells"): solid
//!   when at least half of its cells stop a body. Leaves and flowers do not:
//!   bodies brush through them, and a crown bends out of the way.
//! * Deterministic for a given binary: ordered maps on our side, Rapier with
//!   `enhanced-determinism`.

use crate::body::VoxelBody;
use crate::material::{blocks_ray, is_foliage};
use crate::world::{Brick, ChangeSet, MaterialId, World, AIR, BRICK, CHUNK};
use crate::{RES, VOXEL_M};
use glam::{IVec3, Vec3};
use rapier3d::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

mod contacts;
mod manifolds;
mod spin;
pub(crate) use contacts::Collision;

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
/// Terrain within this many cells of a body's AABB is mirrored into the collider
/// (plus the distance the body can travel in two ticks).
const MARGIN_CELLS: f32 = 3.0 * RES as f32;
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
    /// Pcells left in the collider of one that collides as those.
    collider_cells: usize,
    /// Local collider bounds, excluding non-colliding leaves. Removing cells
    /// in place keeps these bounds conservative until the next rebuild.
    bounds: (Vec3, Vec3),
    fill: Fill,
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

/// How far ahead a moving body's contacts are looked for: one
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

/// Drag rate for a sample of a body at speed `relative` through the water.
/// Resistance grows with the speed. Water faster than 3 m/s past a body
/// goes on taking hold of it (a fall on a wheel, a ball shot into a lake).
fn drag_rate(relative: Vec3) -> f32 {
    let v = relative.length();
    WATER_DRAG + (0.55 * v).min(3.0) + (1.5 * (v - 3.0)).clamp(0.0, 10.0)
}

/// Integrate the actual displaced volume in 10 cm blocks. Collider cells are
/// rounded by majority and can miss the edges of a thin floating board.
fn water_samples(body: &VoxelBody) -> Vec<WaterSample> {
    let mut width = RES;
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
    terrain: ColliderHandle,
    /// Chunk (with ≥ 1 mirrored brick) → world revision the collider reflects.
    chunks: BTreeMap<(i32, i32, i32), u64>,
    /// Mirrored blocks of the terrain (coordinates in [`BLOCK`]s).
    bricks: BTreeSet<(i32, i32, i32)>,
    handles: BTreeMap<u64, Handle>,
    /// Colliders worked out ahead for bodies about to be inserted.
    ready: BTreeMap<u64, Collider>,
    spin: spin::Spin,
    /// What the joints and contacts of the last step carried.
    reactions: contacts::Reactions,
    /// A support touching a resting body when loaded is an existing contact.
    resting: Vec<ColliderHandle>,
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
/// manifold. Falling crowns can brush past branches.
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
        // what a physics cell is made of: branches thinner than it count
        let made_of = |q: IVec3, f: &dyn Fn(MaterialId) -> bool| {
            (0..RES * RES * RES).any(|i| f(world.material(q * RES + IVec3::new(i % RES, i / RES % RES, i / (RES * RES)))))
        };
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

/// Did a run of cells begin or cease to stop bodies?
fn changes_solidity(run: &crate::world::CellRun) -> bool {
    stops(run.old) != stops(run.new)
}

/// The first and last corner of what an edit made solid or open.
fn solidity_bounds(cs: &ChangeSet) -> Option<Span> {
    cs.runs.iter().filter(|r| changes_solidity(r)).map(|r| (r.start, r.start + IVec3::X * (r.len as i32 - 1))).reduce(join)
}

/// Is the pcell of brick `b` solid?
fn stops_half(b: &Brick) -> bool {
    match b {
        Brick::Empty => false,
        Brick::Uniform(m) => stops(*m),
        b => 2 * b.bits_where(&stops).iter().map(|w| w.count_ones() as i32).sum::<i32>() >= BRICK * BRICK * BRICK,
    }
}

/// Is the pcell `q` of the terrain solid? Unloaded land counts as solid.
fn solid(world: &World, q: IVec3) -> bool {
    world.brick(q).is_none_or(stops_half)
}

fn exposed(world: &World, q: IVec3) -> bool {
    solid(world, q) && NEIGH.iter().any(|&n| !solid(world, q + n))
}

/// How many cells of a body make a pcell of its collider.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fill {
    /// Leaves do not count: only wood carries a fallen tree. A tuft of
    /// nothing but leaves still needs contacts of its own.
    structural: bool,
    /// So many cells make it solid.
    least: i32,
}

/// Cells from the first corner to the last, both included.
type Span = (IVec3, IVec3);

/// The shape a body collides as.
enum Form {
    /// A simple piece: a few boxes that enclose its cells exactly or nearly
    /// (see [`simplify`]).
    Boxes(Vec<Span>),
    /// Anything else: its pcells.
    Grid(SharedShape, Vec<IVec3>),
}

/// The collider of a body, off the simulation thread for a big part.
pub(crate) struct Collider {
    form: Form,
    fill: Fill,
}

/// What a body has in one pcell: of the cells that stop a body, and of all.
#[derive(Clone, Copy)]
struct Inside {
    count: [i32; 2],
    span: [Span; 2],
}

impl Inside {
    const NONE: Self = Self { count: [0; 2], span: [(IVec3::MAX, IVec3::MIN); 2] };

    fn add(&mut self, at: IVec3, m: MaterialId) {
        for k in usize::from(is_foliage(m))..2 {
            self.count[k] += 1;
            self.span[k] = join(self.span[k], (at, at));
        }
    }
}

impl Collider {
    /// `run` gets every run of the body's cells along x (first cell and
    /// length, in y, z, x order), so that clearing them from the terrain
    /// takes no second traversal of a sparse crown.
    pub(crate) fn new(b: &VoxelBody, mut run: impl FnMut(IVec3, u32)) -> Self {
        let size = (b.dims + IVec3::splat(RES - 1)) / RES;
        // layers of pcells on all cores for a big body, each with its runs
        let layer = |cy: i32| {
            let (mut runs, mut inside) = (vec![], vec![Inside::NONE; (size.x * size.z) as usize]);
            let mut row = vec![AIR; b.dims.x as usize];
            for y in cy * RES..((cy + 1) * RES).min(b.dims.y) {
                for z in 0..b.dims.z {
                    if !b.cells.row(y, z, &mut row) {
                        continue;
                    }
                    let mut from = 0;
                    for part in row.chunk_by(|&a, &b| (a == AIR) == (b == AIR)) {
                        if part[0] != AIR {
                            runs.push((IVec3::new(from, y, z), part.len() as u32));
                        }
                        from += part.len() as i32;
                    }
                    for (x, &m) in row.iter().enumerate().filter(|c| *c.1 != AIR) {
                        let x = x as i32;
                        inside[(x / RES + size.x * (z / RES)) as usize].add(IVec3::new(x, y, z), m);
                    }
                }
            }
            (runs, inside)
        };
        let layers: Vec<i32> = (0..size.y).collect();
        let layers = if b.cells.len() >= 1 << 22 { crate::gen::par_map(&layers, |&y| layer(y)) } else { layers.iter().map(|&y| layer(y)).collect() };
        for (c, n) in layers.iter().flat_map(|(runs, _)| runs) {
            run(*c, *n);
        }
        let inside = |q: IVec3| &layers[q.y as usize].1[(q.x + size.x * q.z) as usize];
        let all = || (0..size.x).flat_map(|x| (0..size.y).flat_map(move |y| (0..size.z).map(move |z| IVec3::new(x, y, z))));
        let structural = all().any(|q| inside(q).count[0] > 0);
        let kind = usize::from(!structural);
        let holding = |least: i32| all().filter(move |&q| inside(q).count[kind] >= least);
        // Half of what a sheet as thick as this has in a pcell.
        let mut least = (b.dims.min(IVec3::splat(RES)).element_product() + 1) / 2;
        let spans: Vec<Span> = holding(1).take(MAX_BOX_CELLS + 1).map(|q| inside(q).span[kind]).collect();
        let form = simplify(spans).map(Form::Boxes).unwrap_or_else(|| {
            let mut keys: Vec<IVec3> = holding(least).collect();
            if keys.is_empty() {
                least = 1;
                keys = holding(least).collect();
            }
            Form::Grid(SharedShape::voxels(Vector::splat(PCELL_M), &keys), keys)
        });
        Self { form, fill: Fill { structural, least } }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (lo, hi) = match &self.form {
            Form::Boxes(b) => b.iter().copied().reduce(join).expect("a body has cells"),
            Form::Grid(_, keys) => {
                let (lo, hi) = keys.iter().map(|&k| (k, k)).reduce(join).expect("a body has cells");
                (lo * RES, hi * RES + IVec3::splat(RES - 1))
            }
        };
        (lo.as_vec3(), (hi + IVec3::ONE).as_vec3())
    }

    fn cells(&self) -> usize {
        match &self.form {
            Form::Boxes(b) => b.len(),
            Form::Grid(_, keys) => keys.len(),
        }
    }
}

impl Fill {
    /// Is the pcell `q` of `b` part of its collider?
    fn holds(self, b: &VoxelBody, q: IVec3) -> bool {
        let lo = q * RES;
        let hi = (lo + IVec3::splat(RES)).min(b.dims);
        let counts = |m: MaterialId| m != AIR && !(self.structural && is_foliage(m));
        let cells = (lo.z..hi.z).flat_map(|z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| IVec3::new(x, y, z))));
        cells.filter(|&c| counts(b.cells.get(c))).count() as i32 >= self.least
    }
}

fn mirror_bounds(b: &VoxelBody, (lo, hi): (Vec3, Vec3)) -> (Vec3, Vec3) {
    let centre = b.to_world((lo + hi) * 0.5);
    let h = (hi - lo) * 0.5;
    let span = (b.rot * Vec3::X).abs() * h.x + (b.rot * Vec3::Y).abs() * h.y + (b.rot * Vec3::Z).abs() * h.z;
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
        manifolds::configure(&mut pw);
        pw.gravity = Vector::new(0.0, -GRAVITY_MS2, 0.0);
        pw.integration_parameters.dt = crate::sim::DT as f32;
        let terrain = pw.insert_collider(ColliderBuilder::voxels(Vector::splat(PCELL_M), &[]).friction(0.8).build(), None);
        Self {
            pw,
            terrain,
            chunks: BTreeMap::new(),
            bricks: BTreeSet::new(),
            handles: BTreeMap::new(),
            ready: BTreeMap::new(),
            spin: spin::Spin::default(),
            reactions: contacts::Reactions::default(),
            resting: Vec::new(),
            mechanisms: BTreeMap::new(),
            controls: vec![],
            anchor: None,
            joints: BTreeMap::new(),
            stats: PhysicsStats::default(),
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
        let pb = IVec3::splat(BLOCK);
        let mut gone = BTreeSet::new();
        for &c in chunks {
            self.chunks.remove(&key(c));
            if self.bricks.is_empty() {
                continue;
            }
            let lo = (c * CHUNK).div_euclid(pb) - IVec3::ONE;
            let hi = ((c + IVec3::ONE) * CHUNK - IVec3::ONE).div_euclid(pb) + IVec3::ONE;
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

    /// Mirror block `gb` of the terrain into the collider: its exposed pcells.
    fn load_block(&mut self, world: &World, gb: IVec3) {
        self.bricks.insert(key(gb));
        self.stats.bricks_mirrored = self.bricks.len();
        const CHUNKS: i32 = BLOCK / CHUNK;
        // An air-only interior cannot contain an exposed solid, whatever
        // its neighbours hold. Still mirror its revision: a later edit may
        // add the first solid. Unloaded chunks are conservatively solid.
        let mut empty = true;
        for i in 0..CHUNKS * CHUNKS * CHUNKS {
            let c = gb * CHUNKS + IVec3::new(i % CHUNKS, i / CHUNKS % CHUNKS, i / (CHUNKS * CHUNKS));
            if let Some(ch) = world.chunk(c) {
                self.chunks.entry(key(c)).or_insert(ch.revision);
                empty &= ch.is_collapsed() && matches!(ch.brick(0), Brick::Empty);
            } else {
                empty = false;
            }
        }
        if empty {
            return;
        }
        // the solid pcells of the block and a border of one, read chunk by
        // chunk, then the exposed ones
        const N: i32 = BRICK + 2;
        const SIDE: i32 = CHUNK / BRICK;
        let base = gb * BRICK - IVec3::ONE;
        let mut g = [false; (N * N * N) as usize];
        let hi = base + IVec3::splat(N);
        let (first, last) = (base.div_euclid(IVec3::splat(SIDE)), (hi - IVec3::ONE).div_euclid(IVec3::splat(SIDE)));
        for cz in first.z..=last.z {
            for cy in first.y..=last.y {
                for cx in first.x..=last.x {
                    let coord = IVec3::new(cx, cy, cz);
                    let chunk = world.chunk(coord);
                    let origin = coord * SIDE;
                    let (lo, end) = (base.max(origin), hi.min(origin + IVec3::splat(SIDE)));
                    let uniform = match chunk {
                        None => Some(true),
                        Some(c) if c.is_collapsed() => Some(stops_half(c.brick(0))),
                        _ => None,
                    };
                    if uniform == Some(false) {
                        continue;
                    }
                    for z in lo.z..end.z {
                        for y in lo.y..end.y {
                            for x in lo.x..end.x {
                                let (d, l) = (IVec3::new(x, y, z) - base, IVec3::new(x, y, z) - origin);
                                g[(d.x + N * (d.y + N * d.z)) as usize] =
                                    uniform.unwrap_or_else(|| stops_half(chunk.unwrap().brick((l.x + SIDE * (l.y + SIDE * l.z)) as usize)));
                            }
                        }
                    }
                }
            }
        }
        let at = |l: IVec3| g[(l.x + N * (l.y + N * l.z)) as usize];
        for z in 1..=BRICK {
            for y in 1..=BRICK {
                for x in 1..=BRICK {
                    let l = IVec3::new(x, y, z);
                    if at(l) && NEIGH.iter().any(|&n| !at(l + n)) {
                        self.voxels_mut().set_voxel(base + l, true);
                        self.stats.terrain_voxels += 1;
                    }
                }
            }
        }
    }

    /// Bring the terrain collider and the Rapier bodies up to date with the
    /// engine state. Call once per tick, after all edits, before [`Physics::step`].
    pub fn sync(&mut self, world: &World, changes: &[ChangeSet], bodies: &[VoxelBody]) {
        let t = std::time::Instant::now();
        let pb = IVec3::splat(BLOCK);
        // 1. world edits → collider cells
        self.mirror_edits(world, changes);
        // 2. mirror terrain around every body (sleeping ones too: they rest on it)
        let tm = std::time::Instant::now();
        for b in bodies {
            // A tree's crown can dwarf its actual collider. Mirror the
            // terrain around the solid shape.
            let bounds = match (self.handles.get(&b.id), self.ready.get(&b.id)) {
                (Some(h), _) if h.revision == b.revision => h.bounds,
                (_, Some(c)) => c.bounds(),
                _ => (Vec3::ZERO, b.dims.as_vec3()),
            };
            let (bl, bh) = spin::swept_bounds(b, bounds, mirror_bounds(b, bounds));
            let m = MARGIN_CELLS + b.linvel.length() / VOXEL_M * crate::sim::DT as f32 * 2.0;
            let b0 = (bl - Vec3::splat(m)).floor().as_ivec3().div_euclid(pb);
            let b1 = (bh + Vec3::splat(m)).floor().as_ivec3().div_euclid(pb);
            for z in b0.z..=b1.z {
                for y in b0.y..=b1.y {
                    for x in b0.x..=b1.x {
                        let gb = IVec3::new(x, y, z);
                        if !self.bricks.contains(&key(gb)) {
                            self.load_block(world, gb);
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
            let collider = self.ready.remove(&b.id).unwrap_or_else(|| Collider::new(b, |_, _| {}));
            let rb = self.insert_body(b, &collider);
            self.handles.insert(
                b.id,
                Handle {
                    rb,
                    revision: b.revision,
                    collider_cells: collider.cells(),
                    bounds: collider.bounds(),
                    fill: collider.fill,
                    samples: None,
                    submerged: 0.0,
                    last: WaterForce::default(),
                    water_rev: None,
                    unbalanced: false,
                    settled: false,
                    pre: (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
                    pre_pose: Pose::from_parts(Vec3::ZERO, glam::Quat::IDENTITY),
                    may_hit: false,
                    boxed: matches!(collider.form, Form::Boxes(_)),
                },
            );
        }
        // 4. wake bodies near edited terrain (a support may have been dug away)
        for (lo, hi) in changes.iter().filter_map(solidity_bounds) {
            let (lo, hi) = (lo.as_vec3() - Vec3::splat(2.0), hi.as_vec3() + Vec3::splat(3.0));
            for b in bodies {
                let (bl, bh) = b.world_aabb();
                if bl.cmple(hi).all() && bh.cmpge(lo).all() {
                    if let Some(h) = self.handles.get(&b.id) {
                        self.pw.wake_up(h.rb, true);
                    }
                }
            }
        }
        self.stats.last_sync_us = t.elapsed().as_micros() as u64;
        self.stats.max_sync_us = self.stats.max_sync_us.max(self.stats.last_sync_us);
    }

    /// Bring the mirrored blocks up to date with `changes`: the pcells that
    /// changed, and their neighbours, whose exposure may have.
    fn mirror_edits(&mut self, world: &World, changes: &[ChangeSet]) {
        for cs in changes {
            for c in &cs.chunks {
                if let Some(r) = self.chunks.get_mut(&key(*c)) {
                    *r = cs.revision;
                }
            }
        }
        if self.bricks.is_empty() {
            return;
        }
        // An edit spans few blocks and many runs: each block is looked up once.
        let pb = IVec3::splat(BLOCK);
        let mut near = crate::fasthash::FastMap::default();
        let mut changed = crate::fasthash::FastSet::default();
        let mut touched = BTreeSet::new();
        for run in changes.iter().flat_map(|cs| &cs.runs).filter(|r| changes_solidity(r)) {
            for (p, l) in run.segments(BLOCK) {
                let block = p.div_euclid(pb);
                if !*near.entry(key(block)).or_insert_with(|| NEIGH27.iter().any(|&d| self.bricks.contains(&key(block + d)))) {
                    continue;
                }
                let (q0, q1) = (p.div_euclid(IVec3::splat(RES)), l.div_euclid(IVec3::splat(RES)));
                for x in q0.x..=q1.x {
                    let q = q0.with_x(x);
                    // (the runs of a dense edit pass through the same pcell row by row)
                    if changed.insert(q) {
                        touched.insert(key(q));
                        touched.extend(NEIGH.map(|n| key(q + n)));
                    }
                }
            }
        }
        // in a fixed order
        for (x, y, z) in touched {
            let q = IVec3::new(x, y, z);
            if self.bricks.contains(&key(q.div_euclid(IVec3::splat(BRICK)))) {
                self.set_cell(q, exposed(world, q));
            }
        }
    }

    /// The collider of body `id`, worked out ahead (the body's shape must
    /// not change before it is inserted).
    pub(crate) fn set_ready(&mut self, id: u64, collider: Collider) {
        self.ready.insert(id, collider);
    }

    /// A carve only removes material. An occupied collider cell can disappear
    /// inside the edited box; nothing outside it changes unless the last
    /// majority cell disappears and the thin-shape fallback takes over.
    fn patch_body(&mut self, b: &VoxelBody) -> bool {
        let Some(h) = self.handles.get_mut(&b.id) else { return false };
        let Some((_, lo, hi)) = b.edit_bounds.filter(|&(rev, _, _)| h.revision == rev && b.revision == rev + 1) else { return false };
        let (lo, hi) = (lo / RES, hi / RES);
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
                    if vox.voxel_state(q).is_some_and(|s| !s.is_empty()) && !h.fill.holds(b, q) {
                        vox.set_voxel(q, false);
                        h.collider_cells -= 1;
                    }
                }
            }
        }
        if h.collider_cells == 0 {
            return false;
        }
        rb.set_additional_mass_properties(MassProperties::with_inertia_matrix(b.mass.com * VOXEL_M, b.mass.mass_kg, b.mass.inertia), true);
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
        if !h.fill.structural || !b.shed_bricks.as_ref().is_some_and(|(rev, _)| *rev == h.revision && b.revision == rev + 1) {
            return false;
        }
        let rb = &mut self.pw.bodies[h.rb];
        rb.set_additional_mass_properties(MassProperties::with_inertia_matrix(b.mass.com * VOXEL_M, b.mass.mass_kg, b.mass.inertia), false);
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
            Form::Grid(shape, _) => vec![ColliderBuilder::new(shape.clone())],
        };
        for col in cols {
            let c = self.pw.insert_collider(col.density(0.0).friction(0.7).restitution(0.05).build(), Some(h));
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

    /// Buoyancy and drag from the water volume, set as the bodies' user
    /// force and torque for the next step, with the push of a step in the
    /// water level across the body. Each sample carries the occupied volume
    /// of its block. (What the bodies do to the water: [`crate::water::Water::obstruct`].)
    pub fn apply_water(&mut self, world: &World, water: &mut crate::water::Water, bodies: &[VoxelBody]) -> Vec<WaterForce> {
        let t = std::time::Instant::now();
        let g = -self.pw.gravity.y;
        let cm = VOXEL_M;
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
                let fill = water.submerged(world, p / cm, height);
                let arm = p - com;
                // Deeper water on one side than on the other: what a
                // body holding water back, or met by a surge, is pushed
                // with. Over the 20 cm the level steps across.
                let drop = water.head_drop(world, p / cm, &mut heads);
                if drop != Vec3::ZERO {
                    let f = drop.clamp_length_max(MAX_HEAD_M) * (WATER_DENSITY * g * sample.share * vol / 0.2);
                    wf.force += f;
                    wf.torque += arm.cross(f);
                }
                if fill == 0.0 {
                    continue;
                }
                let dv = fill * sample.share * vol;
                let relative = v + w.cross(arm) - water.current(p / cm);
                let drag = drag_rate(relative).min(most_drag.max(WATER_DRAG));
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
        let count = spin::slices(&self.pw, &self.handles);
        // Keep the last tick's contacts even when one pass suffices.
        // Fracture can replace the colliders before impacts are queried.
        let mut reactions = contacts::Reactions::default();
        self.pw.integration_parameters.dt = dt / count as f32;
        for _ in 0..count {
            for (&id, h) in &mut self.handles {
                let params = &self.pw.integration_parameters;
                let rb = &mut self.pw.bodies[h.rb];
                h.prepare_contact(rb);
                let n = params.num_solver_iterations + rb.additional_solver_iterations();
                let fixed_axis = self.mechanisms.get(&id).is_some_and(|m| m.world_axis.is_some());
                self.spin.begin(h.rb, rb, params.dt, n, fixed_axis);
            }
            if !(self.resting.is_empty() && trees.is_empty() && self.mechanisms.is_empty()) {
                self.pw.step_with_events(&Contacts { world, trees: &trees, mechanisms: &self.mechanisms }, &());
                for c in self.resting.drain(..) {
                    if let Some(col) = self.pw.colliders.get_mut(c) {
                        col.set_active_hooks(col.active_hooks() - ActiveHooks::FILTER_CONTACT_PAIRS);
                    }
                }
            } else {
                self.pw.step();
            }
            self.spin.end(&mut self.pw.bodies);
            for hit in self.step_impacts() {
                reactions.hit(hit);
            }
            for (&id, &(h, ..)) in &self.joints {
                if let Some(j) = self.pw.impulse_joints.get(h) {
                    *reactions.impulses.entry(id).or_default() += self.joint_impulse(j);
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

    /// What a joint carried in the last step along the directions it locks
    /// and limits, N s (the solver keeps the impulse of one of its substeps).
    fn joint_impulse(&self, ij: &ImpulseJoint) -> f32 {
        let substeps = (self.pw.integration_parameters.num_solver_iterations + JOINT_ITERATIONS) as f32;
        (0..3)
            .map(|k| ij.impulses[k] * ij.impulses[k] + ij.data.limits[k].impulse * ij.data.limits[k].impulse + ij.data.motors[k].impulse.powi(2))
            .sum::<f32>()
            .sqrt()
            * substeps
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

    /// First body (by id) whose collider overlaps the box [`min`, `max`]
    /// (world cells), e.g. the walking player.
    pub fn body_in_box(&self, min: Vec3, max: Vec3) -> Option<u64> {
        let cm = VOXEL_M;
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
    /// is within `reach` cells away from it, at up to `speed` m/s and
    /// [`BLAST_PUSH_NS`] at the centre, falling off linearly to zero at the
    /// reach, with a little spin
    /// from where the push lands on the body.
    pub fn blast(&mut self, at: Vec3, reach: f32, speed: f32) {
        let centre = at * VOXEL_M;
        let reach_m = reach * VOXEL_M;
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

    /// Bodies whose centre of mass sank into solid ground. The terrain
    /// collider mirrors only the exposed skin, and a thin chip can slip
    /// through it: it would fall out of the world, or sink again at once.
    /// Such a body comes up to the first open pcell above and is laid to
    /// rest there; a touch or an edit wakes it as usual. Returns how many.
    pub fn surface_buried(&mut self, world: &World, bodies: &mut [VoxelBody]) -> u32 {
        let mut lifted = 0;
        for b in bodies.iter_mut() {
            if b.sleeping {
                continue;
            }
            let Some(h) = self.handles.get(&b.id) else { continue };
            let com = b.com_world();
            let q = com.floor().as_ivec3().div_euclid(IVec3::splat(RES));
            if !self.mirrors(q * RES) || !solid(world, q) {
                continue;
            }
            let Some(up) = (1..64).find(|&k| !solid(world, q + IVec3::Y * k)) else { continue };
            // the centre ends half a pcell into the open
            b.pos.y += ((q.y + up) * RES) as f32 + 0.5 * RES as f32 - com.y;
            b.prev_pos = b.pos;
            b.linvel = Vec3::ZERO;
            b.angvel = Vec3::ZERO;
            b.sleeping = true;
            let rb = &mut self.pw.bodies[h.rb];
            rb.set_position(Pose::from_parts(b.pos * VOXEL_M, b.rot), false);
            rb.set_linvel(Vec3::ZERO, false);
            rb.set_angvel(Vec3::ZERO, false);
            rb.sleep();
            lifted += 1;
        }
        lifted
    }

    /// Is this cell's brick mirrored into the terrain collider?
    pub fn mirrors(&self, p: IVec3) -> bool {
        self.bricks.contains(&key(p.div_euclid(IVec3::splat(BLOCK))))
    }

    /// Terrain collider occupancy at a cell (tests / debug view).
    pub fn terrain_has(&self, p: IVec3) -> bool {
        let vox = self.pw.colliders[self.terrain].shape().as_voxels().expect("voxels");
        vox.voxel_state(p.div_euclid(IVec3::splat(RES))).is_some_and(|s| !s.is_empty())
    }

    /// Set a body's pose directly (tests: rotate a body in place).
    pub fn teleport(&mut self, b: &VoxelBody) {
        if let Some(h) = self.handles.get(&b.id) {
            self.pw.bodies[h.rb].set_position(Pose::from_parts(b.pos * VOXEL_M, b.rot), true);
        }
    }

    pub fn set_gravity(&mut self, g: Vec3) {
        self.pw.gravity = g;
    }
}

#[cfg(test)]
mod tests {
    use super::{AIR, *};
    use crate::body::density;
    use crate::material::ids::*;
    use crate::scene::{block, dm, dmf};
    use crate::sim::{Command, Sim};
    use crate::world::EditShape;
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

    #[test]
    fn a_simple_piece_collides_as_boxes_that_fit_its_cells() {
        let form = |cells: &mut dyn Iterator<Item = IVec3>| {
            let cells: Vec<_> = cells.map(|c| (c, STONE)).collect();
            let b = VoxelBody::from_world_cells(1, &cells);
            (Collider::new(&b, |_, _| {}), b)
        };
        let block = |lo: IVec3, hi: IVec3| (lo.z..hi.z).flat_map(move |z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| IVec3::new(x, y, z))));
        let boxes = |c: Collider| match c.form {
            Form::Boxes(b) => b,
            Form::Grid(..) => panic!("a grid"),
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
        let water = sim.water.total;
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
        assert_eq!(water, sim.water.total);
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

    #[test]
    fn drag_is_symmetric_and_bounded_at_entry() {
        assert_eq!(drag_rate(Vec3::ZERO), WATER_DRAG);
        assert!(drag_rate(Vec3::X * 4.0) > drag_rate(-Vec3::X));
        assert_eq!(drag_rate(Vec3::X), drag_rate(-Vec3::X));
        assert_eq!(drag_rate(Vec3::Y * 100.0), WATER_DRAG + 13.0);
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
        let room = (dm(4, 8, 40), dm(92, 48, 56));
        let mut w = rock(dm(3, 2, 3), &[room]);
        w.apply_edit(1 << 41, EditShape::Box { min: room.0, max: dm(92, 14, 56) }, WATER);
        let mut sim = Sim::new(w);
        sim.spawn_body(board(0, dm(6, 2, 6), dmf(36.0, 40.0, 45.0)));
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

    /// Water held in the channel past `x0` (dm), litres.
    fn water_past(sim: &Sim, x0: i32) -> f32 {
        let (lo, hi) = (IVec3::new(x0, 8, 40) / 2, IVec3::new(92, 48, 56) / 2); // water cells are 20 cm
        let all = (lo.z..hi.z).flat_map(|z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| IVec3::new(x, y, z))));
        all.map(|c| sim.water.vol(c) as f32).sum::<f32>() * 8.0 / 512.0
    }

    /// A heavy block across the channel: the surge backs up behind it and
    /// the step in the level leans on it. A quarter of each face it fills
    /// stays open (see `Water::obstruct`), so some of it gets past.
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
            for _ in 0..240 {
                sim.step();
                push = push.max(sim.water_forces.first().map_or(0.0, |f| f.force.x));
            }
            assert!(sim.water.balanced());
            (push, water_past(&sim, 52) - still)
        };
        let ((_, open), (push, shut)) = (run(false), run(true));
        eprintln!("litres of the surge past the block after 4 s: open {open}, shut {shut}, push {push} N");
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
        // axle 0.8 m over the still water, a cell from the wall at z = 39
        sim.spawn_body(VoxelBody::from_local(0, dm(17, 17, 12), &cells, dmf(52.0, 14.0, 41.0), Quat::IDENTITY));
        sim.submit(Command::Join {
            kind: crate::joint::JointKind::Hinge as u8,
            a: dmf(60.5, 22.5, 39.5),
            b: dmf(60.5, 22.5, 41.5),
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
        let hub = sim.bodies[0].to_world(dmf(8.5, 8.5, 0.5));
        eprintln!("wheel in the stream: turned {:.0} degrees, hub at {hub}", turned.to_degrees());
        assert!(hub.distance(dmf(60.5, 22.5, 41.5)) < 1.5 * RES as f32, "on its axle: {hub}");
        assert!(turned > std::f32::consts::FRAC_PI_6, "turned with the water: {} degrees", turned.to_degrees());
    }

    /// The current carries a player standing in it; still water does not.
    #[test]
    fn the_current_carries_a_player_and_still_water_does_not() {
        let dt = 1.0 / 60.0;
        let run = |surge: bool| {
            let mut sim = channel(surge, false);
            let mut pl = crate::player::Player::new(dmf(44.0, 8.0, 48.0));
            for _ in 0..360 {
                sim.player_step(&mut pl, Vec3::ZERO, false, dt);
                sim.step();
            }
            pl.pos.x / RES as f32 - 44.0
        };
        let (still, flowing) = (run(false), run(true));
        eprintln!("player in the channel: moved {still:.2} dm in still water, {flowing:.2} in the surge");
        assert!(still.abs() < 0.01 && flowing > 1.0, "still {still}, surge {flowing}");
    }

    /// A felled crown clears every cell it leaves and collides where its
    /// wood is; loose leaves alone still lie on the ground.
    #[test]
    fn flexible_crowns_clear_every_cell_and_keep_leaf_only_contacts() {
        let mut cells = block(dm(2, 1, 1), LEAVES);
        cells.iter_mut().filter(|c| c.0.x < RES).for_each(|c| c.1 = LOG);
        let body = VoxelBody::from_world_cells(1, &cells);
        let mut removed = 0;
        assert_eq!(Collider::new(&body, |_, n| removed += n).bounds(), (Vec3::ZERO, Vec3::splat(RES as f32)), "leaves on wood carry nothing");
        assert_eq!(removed as usize, cells.len());
        cells.retain(|c| c.1 == LEAVES);
        let leaves = VoxelBody::from_world_cells(2, &cells);
        assert_eq!(Collider::new(&leaves, |_, _| ()).bounds(), (Vec3::ZERO, Vec3::splat(RES as f32)));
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
