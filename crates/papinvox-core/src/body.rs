//! Detached voxel bodies.
//!
//! A body owns a dense local voxel grid. Its frame origin is the corner of local
//! cell (0,0,0): `world = pos + rot * local` (units: cells). Rapier sees the
//! same frame in metres, so the drawn volume, the collider and the mass
//! properties share one transform.

use crate::bits::{and, count, Bits};
pub use crate::body_cells::BodyCells;
use crate::material::blocks_ray;
use crate::support::CellSet;
use crate::world::{EditShape, MaterialId, World, AIR, BRICK};
use crate::VOXEL_M;
use glam::{DMat3, DVec3, IVec3, Mat3, Quat, Vec3};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

/// Density (kg/m³) by material id; unknown ids weigh like water.
pub fn density(m: MaterialId) -> f32 {
    crate::material::density(m)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProps {
    pub mass_kg: f32,
    /// Centre of mass, local cell units.
    pub com: Vec3,
    /// Inertia tensor about the COM in local axes, kg·m².
    pub inertia: Mat3,
}

// Pieces keep a fixed local frame across small cuts. Store geometric
// moments by material in cell units (cell centres are half-integers), so a
// cut can subtract the missing cells and a checkpoint can rebuild the same
// sums from the remaining shape.
#[derive(Clone, Debug, Default)]
struct Moments {
    count: f64,
    first: DVec3,
    second: DMat3,
}

impl Moments {
    fn empty() -> Self {
        Self { count: 0.0, first: DVec3::ZERO, second: DMat3::ZERO }
    }

    fn add_run(&mut self, start: IVec3, len: usize, sign: f64) {
        let n = len as f64;
        let weight = sign * n;
        let p = start.as_dvec3() + DVec3::new(n * 0.5, 0.5, 0.5);
        self.count += weight;
        self.first += p * weight;
        self.second += DMat3::from_cols(p * p.x, p * p.y, p * p.z) * weight;
        self.second.x_axis.x += weight * (n * n - 1.0) / 12.0;
    }

    /// Cells of the brick with this corner. (All these sums come out exact,
    /// so it does not matter how the cells are grouped.)
    fn add_brick(&mut self, corner: IVec3, cells: &Bits, sign: f64) {
        /// How many cells a row has, the sum of their places and that of the
        /// squares.
        const ROW: [[u16; 3]; 256] = {
            let mut all = [[0; 3]; 256];
            let mut i = 0;
            while i < 8 * 256 {
                let (row, x) = (i / 8, i as u16 % 8);
                if row >> x & 1 != 0 {
                    all[row] = [all[row][0] + 1, all[row][1] + x, all[row][2] + x * x];
                }
                i += 1;
            }
            all
        };
        let (mut n, mut sum, mut squares, mut products) = (0, IVec3::ZERO, IVec3::ZERO, IVec3::ZERO);
        for (z, w) in cells.iter().enumerate().filter(|w| *w.1 != 0) {
            for (y, row) in w.to_le_bytes().into_iter().enumerate() {
                let [many, x, xx] = ROW[row as usize].map(i32::from);
                let (y, z) = (y as i32, z as i32);
                n += many;
                sum += IVec3::new(x, many * y, many * z);
                squares += IVec3::new(xx, many * y * y, many * z * z);
                products += IVec3::new(many * y * z, x * z, x * y);
            }
        }
        let (n, sum, at) = (f64::from(n), sum.as_dvec3(), corner.as_dvec3() + 0.5);
        let (n, sum) = (n * sign, sum * sign);
        self.count += n;
        self.first += sum + at * n;
        let [yz, xz, xy] = (products.as_dvec3() * sign).to_array();
        let [xx, yy, zz] = (squares.as_dvec3() * sign).to_array();
        let local = DMat3::from_cols(DVec3::new(xx, xy, xz), DVec3::new(xy, yy, yz), DVec3::new(xz, yz, zz));
        let outer = |a: DVec3, b: DVec3| DMat3::from_cols(a * b.x, a * b.y, a * b.z);
        self.second += local + outer(at, sum) + outer(sum, at) + outer(at, at) * n;
    }
}

type MaterialMoments = std::collections::BTreeMap<MaterialId, Moments>;

fn mass_of(moments: &MaterialMoments) -> MassProps {
    let s = VOXEL_M as f64;
    let mut total = Moments::empty();
    for (&m, props) in moments {
        let kg = density(m) as f64 * s.powi(3);
        total.count += props.count * kg;
        total.first += props.first * kg;
        total.second += props.second * kg;
    }
    if total.count <= 0.0 {
        return MassProps { mass_kg: 0.0, com: Vec3::ZERO, inertia: Mat3::ZERO };
    }
    let com = total.first / total.count;
    let central = (total.second - DMat3::from_cols(com * com.x, com * com.y, com * com.z) * total.count) * (s * s);
    let trace = central.x_axis.x + central.y_axis.y + central.z_axis.z + total.count * s * s / 6.0;
    MassProps { mass_kg: total.count as f32, com: com.as_vec3(), inertia: (DMat3::from_diagonal(DVec3::splat(trace)) - central).as_mat3() }
}

/// The same cells in a box that begins `by` cells earlier. (Exact as well.)
fn shifted(moments: &MaterialMoments, by: IVec3) -> MaterialMoments {
    let by = by.as_dvec3();
    let outer = |a: DVec3, b: DVec3| DMat3::from_cols(a * b.x, a * b.y, a * b.z);
    let of = |m: &Moments| Moments {
        count: m.count,
        first: m.first + by * m.count,
        second: m.second + outer(by, m.first) + outer(m.first, by) + outer(by, by) * m.count,
    };
    moments.iter().map(|(&k, m)| (k, of(m))).collect()
}

/// A brick and those that touch one of these cells of it: from, to.
fn beside(b: IVec3, cells: &Bits) -> (IVec3, IVec3) {
    let (lo, hi) = crate::bits::span(cells);
    (b - IVec3::select(lo.cmpeq(IVec3::ZERO), IVec3::ONE, IVec3::ZERO), b + IVec3::select(hi.cmpeq(IVec3::splat(BRICK - 1)), IVec3::ONE, IVec3::ZERO))
}

const LARGE_PIECE: usize = 32 * 1024;

/// So many changes are known one after the other: several blows of a tick, or
/// the ticks between two frames.
const CUTS_KNOWN: usize = 8;

/// Something was taken out of a body, and that is all.
#[derive(Clone, Debug)]
struct Cut {
    /// Which revision of it that was done to: it made the next one.
    was: u64,
    /// The bricks that changed, by their places, and those beside a cell that
    /// went.
    bricks: Arc<[IVec3]>,
    /// It lost leaves and nothing else.
    leaves: bool,
}

/// The last few of them, one after the other, with the last at the end.
#[derive(Clone, Debug, Default)]
struct Past(Vec<Cut>);

impl Past {
    fn note(&mut self, was: u64, bricks: Vec<IVec3>, leaves: bool) {
        if self.0.last().is_some_and(|c| c.was + 1 != was) {
            self.0.clear();
        }
        if self.0.len() == CUTS_KNOWN {
            self.0.remove(0);
        }
        self.0.push(Cut { was, bricks: bricks.into(), leaves });
    }

    /// All there was from `revision` to `now`, if nothing else was done.
    fn since(&self, revision: u64, now: u64) -> Option<&[Cut]> {
        self.0.last().filter(|c| c.was + 1 == now)?;
        self.0.iter().position(|c| c.was == revision).map(|i| &self.0[i..])
    }

    /// The bricks of these, each once.
    fn bricks(some: &[Cut]) -> Cow<'_, [IVec3]> {
        if let [one] = some {
            return Cow::Borrowed(&one.bricks[..]);
        }
        let mut all: Vec<IVec3> = some.iter().flat_map(|c| c.bricks.iter().copied()).collect();
        all.sort_unstable_by_key(|b| (b.z, b.y, b.x));
        all.dedup();
        Cow::Owned(all)
    }
}

/// The moments of the solid cells of a grid, by material.
fn grid_moments(cells: &BodyCells) -> MaterialMoments {
    moments_of(cells, &cells.masks().collect::<Vec<_>>(), IVec3::ZERO)
}

/// Add `some` of them (-1: take them away).
fn add_moments(all: &mut MaterialMoments, some: &MaterialMoments, sign: f64) {
    for (&m, part) in some {
        let of = all.entry(m).or_insert_with(Moments::empty);
        of.count += part.count * sign;
        of.first += part.first * sign;
        of.second += part.second * sign;
    }
}

/// Those of `some` of the cells, in a box from `min` on.
fn moments_of(cells: &BodyCells, some: &[(IVec3, Bits)], min: IVec3) -> MaterialMoments {
    // (sums of quarters far below 2^51: exact in whatever parts)
    let of = |some: &[(IVec3, Bits)]| {
        let mut out = MaterialMoments::new();
        for (at, own) in some {
            for (m, cells) in cells.brick(*at * BRICK).into_iter().flat_map(crate::bits::kinds) {
                out.entry(m).or_insert_with(Moments::empty).add_brick(*at * BRICK - min, &and(&cells, own), 1.0);
            }
        }
        out.retain(|_, own| own.count != 0.0);
        out
    };
    let mut all = MaterialMoments::new();
    crate::crew::heaps(some, of).iter().for_each(|part| add_moments(&mut all, part, 1.0));
    all
}

/// Explicit mass model for mixed materials: every cell is a solid
/// 0.1 m cube of density ρ(material). COM = Σ mᵢ pᵢ / M; inertia about the COM
/// = Σ cube self-inertia (m s²/6 per axis) + point-mass terms (parallel axis).
pub fn mass_properties(cells: impl Iterator<Item = (IVec3, MaterialId)>, density: impl Fn(MaterialId) -> f32) -> MassProps {
    let s = VOXEL_M as f64;
    let vol = s * s * s;
    let (mut m_sum, mut first, mut second) = (0.0f64, DVec3::ZERO, DMat3::ZERO);
    for (c, mat) in cells {
        let m = density(mat) as f64 * vol;
        let p = (c.as_dvec3() + DVec3::splat(0.5)) * s; // metres, local
        m_sum += m;
        first += p * m;
        second += DMat3::from_cols(p * p.x, p * p.y, p * p.z) * m;
    }
    if m_sum <= 0.0 {
        return MassProps { mass_kg: 0.0, com: Vec3::ZERO, inertia: Mat3::ZERO };
    }
    let c = first / m_sum;
    let tr = second.x_axis.x + second.y_axis.y + second.z_axis.z;
    let about_origin = DMat3::from_diagonal(DVec3::splat(tr)) - second;
    let cc = DMat3::from_cols(c * c.x, c * c.y, c * c.z);
    let shift = (DMat3::from_diagonal(DVec3::splat(c.length_squared())) - cc) * m_sum;
    let cube = DMat3::from_diagonal(DVec3::splat(m_sum * s * s / 6.0));
    let inertia = about_origin - shift + cube;
    MassProps { mass_kg: m_sum as f32, com: (c / s).as_vec3(), inertia: inertia.as_mat3() }
}

/// Iterator over a body's solid cells (see [`VoxelBody::solid_cells`]).
pub struct SolidCells<'a> {
    cells: &'a BodyCells,
    row: Vec<MaterialId>,
    /// The row in `row` and the cursor in it.
    at: IVec3,
    x: usize,
    /// The next row to read.
    next: (i32, i32),
}

impl Iterator for SolidCells<'_> {
    type Item = (IVec3, MaterialId);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let d = self.cells.dims();
        loop {
            while self.x < self.row.len() {
                let m = self.row[self.x];
                self.x += 1;
                if m != AIR {
                    return Some((IVec3::new(self.x as i32 - 1, self.at.y, self.at.z), m));
                }
            }
            let (y, z) = self.next;
            if z >= d.z || d.x <= 0 || d.y <= 0 {
                return None;
            }
            self.at = IVec3::new(0, y, z);
            self.x = if self.cells.row(y, z, &mut self.row) { 0 } else { self.row.len() };
            self.next = if y + 1 == d.y { (0, z + 1) } else { (y + 1, z) };
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyHit {
    pub t: f32,
    pub local_cell: IVec3,
    pub local_normal: IVec3,
    /// Normal rotated into world space.
    pub normal: Vec3,
    pub material: MaterialId,
}

/// Rigid motion: velocity of any point = linvel + angvel × (p − com).
#[derive(Clone, Copy, Debug, Default)]
pub struct Motion {
    /// World COM, cells.
    pub com: Vec3,
    /// m/s
    pub linvel: Vec3,
    /// rad/s
    pub angvel: Vec3,
}

impl Motion {
    /// Velocity (m/s) of the material point at world position `p` (cells).
    pub fn at(&self, p: Vec3) -> Vec3 {
        self.linvel + self.angvel.cross((p - self.com) * VOXEL_M)
    }
}

#[derive(Clone, Debug)]
pub struct VoxelBody {
    /// Persistent engine id (the Rapier handle is transient runtime data).
    pub id: u64,
    pub dims: IVec3,
    /// Local cells over `0..dims` (8³ bricks, the empty ones not stored).
    /// Copies of a body share them until one of the two is written.
    pub cells: Arc<BodyCells>,
    pub solid: usize,
    /// Shape revision: bumps on every local change (collider / GPU rebuild key).
    pub revision: u64,
    /// Pose of the local origin (world cells).
    pub pos: Vec3,
    pub rot: Quat,
    /// Solver translation before the rounded conversion to world cells.
    /// A public edit of `pos` invalidates it (see `position_m`).
    pub(crate) origin_m: Vec3,
    /// Pose at the previous tick (render interpolation).
    pub prev_pos: Vec3,
    pub prev_rot: Quat,
    /// Centre-of-mass velocity, m/s.
    pub linvel: Vec3,
    /// rad/s, world axes.
    pub angvel: Vec3,
    pub sleeping: bool,
    pub mass: MassProps,
    /// World cell the local cell (0, 0, 0) occupied when the body was cut
    /// out of the world: appearance patterns stay where they were on it.
    /// Visual only (not part of the digest).
    pub pattern: IVec3,
    moments: MaterialMoments,
    moments_revision: u64,
    /// What was taken out of it lately (see [`Self::cut_since`]).
    cuts: Past,
    /// A felled tree coming down or losing its leaves (see [`crate::fall`]).
    pub fall: Option<crate::fall::Fall>,
    /// Seconds it has moved slowly enough to fall asleep.
    pub drowsy_s: f32,
    /// Ticks it has been lying still.
    pub still: u32,
    pub(crate) lay: Lay,
    /// It is ground to the others until something moves it.
    pub(crate) bedded: Option<crate::physics::Bed>,
    /// The force of the water it came to rest under, of the last tick it was
    /// awake in (None: it is not known).
    pub rest: Option<crate::physics::WaterForce>,
}

/// Where a body was, its middle (world cells) and how it was turned, when it was
/// last seen to have got away from where it lay before, and for how many ticks
/// it has not got away from there.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lay {
    pub middle: Vec3,
    pub turn: Quat,
    pub ticks: u32,
}

/// A piece none of which gets further than this from where it lay, metres, lies
/// there: a chip between two blocks of a heap is knocked now and then and goes
/// nowhere. It is a length and not a number of cells: one that is wedged in
/// shuffles by as much however small they are, and with the finer ones it was
/// on its way for good and kept the whole heap awake.
const STRAYS_M: f32 = 0.025;

/// How a trunk stands on its cut: the middle of its foot (local cells) and the
/// way it leans (world, horizontal).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stance {
    pub foot: Vec3,
    pub lean: Vec3,
}

/// The spin a trunk starts to go over with (rad/s), enough to clear a broad,
/// level stump.
const FELLING_TIP: f32 = 0.6;

impl VoxelBody {
    pub(crate) fn position_m(&self) -> Vec3 {
        let cm = VOXEL_M;
        if self.origin_m / cm == self.pos {
            self.origin_m
        } else {
            self.pos * cm
        }
    }
    /// Build from world cells (identity rotation, origin at the cluster's min corner).
    pub fn from_world_cells(id: u64, cells: &[(IVec3, MaterialId)]) -> Self {
        Self::from_world_cells_on(id, cells, 1)
    }

    /// [`Self::from_world_cells`] with the body's own grid starting on a
    /// multiple of `grid` cells: with the resolution for `grid`, its 10 cm
    /// collider blocks are those of the grid the cells came from, so that
    /// what a thin crack parted does not overlap as colliders.
    pub fn from_world_cells_on(id: u64, cells: &[(IVec3, MaterialId)], grid: i32) -> Self {
        let (min, max) = cells.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), c| (a.min(c.0), b.max(c.0)));
        let min = min.div_euclid(IVec3::splat(grid)) * grid;
        let dims = max - min + IVec3::ONE;
        let mut grid = BodyCells::new(dims);
        let mut solid = 0;
        for &(p, m) in cells {
            if blocks_ray(m) {
                grid.set(p - min, m);
                solid += 1;
            }
        }
        Self::from_grid(id, dims, grid, solid, min.as_vec3(), Quat::IDENTITY)
    }

    /// A part of `world`, by its bricks. The body's own are the same ones, and
    /// so are its 10 cm collider blocks.
    pub(crate) fn from_bricks(id: u64, world: &World, part: &[(IVec3, Bits)]) -> Self {
        let (lo, hi) = part.iter().fold((IVec3::MAX, IVec3::MIN), |(lo, hi), (b, cells)| {
            let (first, last) = crate::bits::span(cells);
            (lo.min(b * BRICK + first), hi.max(b * BRICK + last))
        });
        let first = lo.div_euclid(IVec3::splat(BRICK));
        let dims = hi + 1 - first * BRICK;
        let brick = |k: usize| world.brick(part[k].0).expect("loaded cells").cells_of(&part[k].1);
        let grid = BodyCells::of_bricks(dims, part.iter().map(|p| p.0 - first), part.iter().map(|p| p.1).collect(), brick);
        let solid = part.iter().map(|(_, cells)| count(cells)).sum();
        Self::from_grid(id, dims, grid, solid, (first * BRICK).as_vec3(), Quat::IDENTITY)
    }

    pub fn from_local(id: u64, dims: IVec3, cells: &[(IVec3, MaterialId)], pos: Vec3, rot: Quat) -> Self {
        let mut grid = BodyCells::new(dims);
        let mut solid = 0;
        for &(c, m) in cells {
            if blocks_ray(m) {
                grid.set(c, m);
                solid += 1;
            }
        }
        Self::from_grid(id, dims, grid, solid, pos, rot)
    }

    fn from_grid(id: u64, dims: IVec3, grid: BodyCells, solid: usize, pos: Vec3, rot: Quat) -> Self {
        let mut b = Self {
            id,
            dims,
            cells: Arc::new(grid),
            solid,
            revision: 1,
            pos,
            rot,
            origin_m: pos * VOXEL_M,
            prev_pos: pos,
            prev_rot: rot,
            linvel: Vec3::ZERO,
            angvel: Vec3::ZERO,
            sleeping: false,
            mass: MassProps { mass_kg: 0.0, com: Vec3::ZERO, inertia: Mat3::ZERO },
            pattern: pos.round().as_ivec3(),
            moments: MaterialMoments::new(),
            moments_revision: 1,
            cuts: Past::default(),
            fall: None,
            drowsy_s: 0.0,
            still: 0,
            lay: Lay { middle: pos, turn: rot, ticks: 0 },
            bedded: None,
            rest: None,
        };
        b.weigh();
        b
    }

    /// Its mass from its cells as they are.
    fn weigh(&mut self) {
        self.moments = grid_moments(&self.cells);
        self.mass = mass_of(&self.moments);
    }

    // A freshly built (or checkpointed) grid already has its moments at
    // this revision. Callers can also edit the public grid and bump its
    // revision directly; the next cut then rebuilds the stale moments.
    pub(crate) fn set_shape_revision(&mut self, revision: u64) {
        self.revision = revision;
        self.moments_revision = revision;
    }

    /// Replace spent or doused fuel without changing connectivity. Keep
    /// point velocities continuous if the new material shifts the centre.
    pub(crate) fn char_cells(&mut self, cells: &[IVec3]) {
        self.turn_cells(&cells.iter().map(|&p| (p, crate::material::ids::CHAR)).collect::<Vec<_>>());
    }

    /// Solid cells become something else that is solid.
    pub(crate) fn turn_cells(&mut self, cells: &[(IVec3, MaterialId)]) {
        let com = self.com_world();
        let own = Arc::make_mut(&mut self.cells);
        for &(p, m) in cells {
            own.set(p, m);
        }
        self.weigh();
        self.linvel += self.angvel.cross((self.com_world() - com) * VOXEL_M);
        self.set_shape_revision(self.revision + 1);
    }

    /// Take out `gone`, loose leaves by the brick: the piece keeps its box
    /// and its frame, and only those bricks have to be drawn again.
    pub(crate) fn drop_cells(&mut self, gone: &[(IVec3, Bits)]) {
        if self.known_moments().is_none() {
            self.moments = grid_moments(&self.cells);
        }
        let com = self.com_world();
        self.clear_bricks(gone, true);
        self.mass = mass_of(&self.moments);
        // the centre of mass moved within the piece: so does its velocity
        self.linvel += self.angvel.cross((self.com_world() - com) * VOXEL_M);
        self.cuts.note(self.revision, gone.iter().map(|g| g.0).collect(), true);
        self.set_shape_revision(self.revision + 1);
    }

    /// Take these solid cells out, for [`Self::into_parts_round`] to see to
    /// what is left.
    pub(crate) fn take_bricks(&mut self, gone: &[(IVec3, Bits)]) {
        self.clear_bricks(gone, self.known_moments().is_some());
    }

    /// Take these solid cells out, for [`Self::into_parts_on`] to see to
    /// what is left.
    pub(crate) fn take_cells(&mut self, gone: &[(IVec3, MaterialId)]) {
        if !gone.is_empty() {
            let cells = Arc::make_mut(&mut self.cells);
            gone.iter().for_each(|g| cells.set(g.0, AIR));
            self.solid -= gone.len();
        }
    }

    fn clear_bricks(&mut self, gone: &[(IVec3, Bits)], moments: bool) {
        if moments {
            add_moments(&mut self.moments, &moments_of(&self.cells, gone, IVec3::ZERO), -1.0);
        }
        Arc::make_mut(&mut self.cells).clear_all(gone);
        self.solid -= gone.iter().map(|g| count(&g.1)).sum::<usize>();
    }

    /// Local coordinates of the solid cells, ordered by y, then z, then x.
    pub fn solid_cells_yzx(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.cells.solid_yzx().map(|(c, _)| c)
    }

    #[inline]
    pub fn get(&self, c: IVec3) -> MaterialId {
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(self.dims).any() {
            return AIR;
        }
        self.cells.get(c)
    }

    /// Solid cells in storage order (x fastest, then y, then z).
    pub fn solid_cells(&self) -> SolidCells<'_> {
        SolidCells { cells: &self.cells, row: vec![AIR; self.dims.x.max(0) as usize], at: IVec3::ZERO, x: usize::MAX, next: (0, 0) }
    }

    /// A blow of `push` N s falls on the point `at` (global cells) of it,
    /// along `dir`, from something that weighs `striker` kg and goes on with
    /// it. It drives that point no faster than `most` m/s, however many came
    /// before it: what goes as fast already gets nothing more. Returns what it
    /// took of it.
    pub(crate) fn knock(&mut self, at: Vec3, dir: Vec3, push: f32, striker: f32, most: f32) -> f32 {
        let arm = (at - self.com_world()) * VOXEL_M;
        let lever = arm.cross(dir);
        let turn = Mat3::from_quat(self.rot);
        let spin = turn * self.mass.inertia.inverse() * turn.transpose() * lever;
        let inv = 1.0 / self.mass.mass_kg + lever.dot(spin);
        let goes = (self.linvel + self.angvel.cross(arm)).dot(dir);
        let took = ((push - striker * goes) / (1.0 + striker * inv)).min((most - goes) / inv);
        if !(took.is_finite() && took > 0.0) {
            return 0.0;
        }
        self.linvel += dir * took / self.mass.mass_kg;
        self.angvel += spin * took;
        self.sleeping = false;
        took
    }

    /// The motion that starts a tree cut loose tipping over towards where it
    /// leans: a spin about the middle of its foot (rad/s, world axes) and the
    /// matching velocity of its centre of mass (m/s). Without it, a tree cut
    /// straight through stands balanced on its cut for long.
    pub fn felling_tip(&self) -> (Vec3, Vec3) {
        self.stance().map_or((Vec3::ZERO, Vec3::ZERO), |s| self.tip(&s, s.lean))
    }

    /// The spin that starts a piece standing like `s` towards `dir`, and the
    /// velocity of its centre of mass that goes with it.
    pub(crate) fn tip(&self, s: &Stance, dir: Vec3) -> (Vec3, Vec3) {
        let w = Vec3::Y.cross(dir) * FELLING_TIP;
        // the foot stays put: the centre of mass turns about it
        (w, w.cross(self.rot * (self.mass.com - s.foot) * VOXEL_M))
    }

    /// How a trunk stands on its cut; none for what is none. Whoever fells a
    /// tree sees to it that it goes over, and that is what it is pushed for.
    /// Nobody pushes a wall, a tower or a house that has come loose, however
    /// tall: they stand or fall by their weight and what they stand on.
    pub(crate) fn stance(&self) -> Option<Stance> {
        let d = self.dims;
        if d.y < (2.0 / VOXEL_M) as i32 {
            return None;
        }
        // where it stands: the lowest 10 cm of it, whatever leaves hang there
        // (and whatever twigs: those of a birch hang lower than its trunk
        // was cut)
        let foot = crate::RES;
        let grown = |c: IVec3| crate::support::fell::wood(self.get(c));
        let stem = self.has_material(crate::material::is_foliage).then(|| self.trunk()).flatten();
        let of_it = |c: &IVec3| stem.is_none_or(|(lo, hi)| c.cmpge(lo).all() && c.cmple(hi).all());
        let mut bottom = self.solid_cells_yzx().filter(|c| of_it(c) && !crate::material::is_foliage(self.get(*c))).peekable();
        let low = bottom.peek()?.y;
        let (mut sum, mut n, mut wood) = (Vec3::ZERO, 0.0f32, 0.0f32);
        let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
        for c in bottom.take_while(|c| c.y < low + foot) {
            sum += c.as_vec3();
            n += 1.0;
            wood += if grown(c) { 1.0 } else { 0.0 };
            lo = lo.min(c);
            hi = hi.max(c);
        }
        let base = sum / n;
        // a stem of grown wood, more than twice as high as it is wide there,
        // and not hollow, as a tower of logs is
        let middle = base.round().as_ivec3();
        // (a few stems side by side carry one crown)
        let leaves = |(m, n): (MaterialId, u64)| if crate::material::is_foliage(m) { n } else { 0 };
        let crowned = || 2 * self.material_counts().into_iter().map(leaves).sum::<u64>() > self.solid as u64;
        let stem = (low..low + 4 * foot).any(|y| grown(middle.with_y(y))) || crowned();
        if 2.0 * wood < n || !stem || 2 * (hi.x - lo.x + 1).max(hi.z - lo.z + 1) >= d.y {
            return None;
        }
        let lean = Vec3::new(self.mass.com.x - base.x, 0.0, self.mass.com.z - base.z);
        let dir = if lean.length() > 0.5 {
            self.rot * lean.normalize()
        } else {
            // standing straight: a direction of its own
            let a = (self.id as f32 * 2.399_963) % std::f32::consts::TAU;
            Vec3::new(a.cos(), 0.0, a.sin())
        };
        Some(Stance { foot: base, lean: dir })
    }

    /// The box that the lowest part of the trunk of a tree is in, and all below
    /// that: of the wood in each layer of 10 cm the thickest lump, where that
    /// gets to be about as thick as it is anywhere further down.
    fn trunk(&self) -> Option<(IVec3, IVec3)> {
        let low = ((self.cells.extent().y + 2) / 3).max(2);
        let mut layers: std::collections::BTreeMap<i32, std::collections::BTreeMap<(i32, i32), u32>> = Default::default();
        for (b, cells) in self.cells.bricks().filter(|(b, _)| b.y < low) {
            let n = cells.iter().filter(|&&m| crate::support::fell::wood(m)).count() as u32;
            if n > 0 {
                layers.entry(b.y).or_default().insert((b.x, b.z), n);
            }
        }
        // the thickest lump of a layer: its cells and its box
        let thickest = |mut of: std::collections::BTreeMap<(i32, i32), u32>| {
            let mut best = (0, IVec3::ZERO, IVec3::ZERO);
            while let Some((at, n)) = of.pop_first() {
                let (mut n, mut lo, mut hi, mut open) = (n, at, at, vec![at]);
                while let Some((x, z)) = open.pop() {
                    (lo, hi) = ((lo.0.min(x), lo.1.min(z)), (hi.0.max(x), hi.1.max(z)));
                    for q in (-1..=1).flat_map(|i| (-1..=1).map(move |k| (x + i, z + k))) {
                        if let Some(m) = of.remove(&q) {
                            n += m;
                            open.push(q);
                        }
                    }
                }
                if n > best.0 {
                    best = (n, IVec3::new(lo.0, 0, lo.1), IVec3::new(hi.0, 0, hi.1));
                }
            }
            best
        };
        let lumps: Vec<_> = layers.into_iter().map(|(y, of)| (y, thickest(of))).collect();
        let most = lumps.iter().map(|l| l.1 .0).max()?;
        let (y, (_, lo, hi)) = lumps.into_iter().find(|l| 2 * l.1 .0 >= most)?;
        // (the cut goes through a layer anywhere)
        let (lo, hi) = (lo.with_y((y - 1).max(0)), hi.with_y(self.cells.extent().y));
        Some((lo * BRICK, (hi + 1) * BRICK - 1))
    }

    /// Horizontal heading for a hull, along the longer local deck axis.
    pub fn bow(&self) -> Vec3 {
        let axis = if self.dims.x >= self.dims.z { Vec3::X } else { Vec3::Z };
        // A tapered hull is lighter at the bow. This survives quarter
        // turns of the blueprint, including a launch facing west or north.
        let trim = (self.mass.com - self.dims.as_vec3() * 0.5).dot(axis);
        let heading = if trim > self.dims.as_vec3().dot(axis) * 0.01 { -axis } else { axis };
        (self.rot * heading).with_y(0.0).normalize_or_zero()
    }

    pub fn to_world(&self, local: Vec3) -> Vec3 {
        self.pos + self.rot * local
    }

    pub fn to_local(&self, world: Vec3) -> Vec3 {
        self.rot.inverse() * (world - self.pos)
    }

    pub fn com_world(&self) -> Vec3 {
        self.to_world(self.mass.com)
    }

    pub fn motion(&self) -> Motion {
        Motion { com: self.com_world(), linvel: self.linvel, angvel: self.angvel }
    }

    /// Interpolated render pose between the previous and current tick.
    pub fn render_pose(&self, alpha: f32) -> (Vec3, Quat) {
        (self.prev_pos.lerp(self.pos, alpha), self.prev_rot.slerp(self.rot, alpha))
    }

    /// World-space AABB (cells) of the local grid box.
    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let d = self.dims.as_vec3();
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for i in 0..8 {
            let c = Vec3::new(if i & 1 != 0 { d.x } else { 0.0 }, if i & 2 != 0 { d.y } else { 0.0 }, if i & 4 != 0 { d.z } else { 0.0 });
            let w = self.to_world(c);
            lo = lo.min(w);
            hi = hi.max(w);
        }
        (lo, hi)
    }

    /// The moments of the cells as they are, where they are kept (for a
    /// large piece).
    fn known_moments(&self) -> Option<&MaterialMoments> {
        (self.moments_revision == self.revision && !self.moments.is_empty()).then_some(&self.moments)
    }

    /// What is seen of it along each of its axes, m²: a hollow crate shows
    /// as much as a full one, a bare tree little.
    pub fn silhouette(&self) -> Vec3 {
        let mut seen: [crate::fasthash::FastMap<(i32, i32), u64>; 3] = Default::default();
        for (q, cells) in self.cells.bricks() {
            let bits = crate::bits::filled(cells);
            let (mut x, mut y, mut z) = (0u64, 0u64, 0u64);
            for (k, &w) in bits.iter().enumerate() {
                z |= w;
                for row in 0..8 {
                    let r = w >> (8 * row) & 0xFF;
                    y |= r << (8 * k);
                    x |= u64::from(r != 0) << (row + 8 * k);
                }
            }
            for (axis, (at, mask)) in [((q.y, q.z), x), ((q.x, q.z), y), ((q.x, q.y), z)].into_iter().enumerate() {
                *seen[axis].entry(at).or_default() |= mask;
            }
        }
        Vec3::from_array(seen.map(|s| s.values().map(|m| m.count_ones()).sum::<u32>() as f32)) * VOXEL_M * VOXEL_M
    }

    /// Cells of each material. It knows them: a felled tree is millions of
    /// cells.
    pub fn material_counts(&self) -> HashMap<MaterialId, u64> {
        if let Some(known) = self.known_moments() {
            return known.iter().filter(|(_, v)| v.count > 0.0).map(|(&m, v)| (m, v.count as u64)).collect();
        }
        let mut out = HashMap::new();
        for (_, m) in self.solid_cells() {
            *out.entry(m).or_insert(0) += 1;
        }
        out
    }

    /// Is any of it of a material that `is` accepts?
    pub fn has_material(&self, is: impl Fn(MaterialId) -> bool) -> bool {
        match self.known_moments() {
            Some(known) => known.iter().any(|(&m, v)| v.count > 0.0 && is(m)),
            None => self.solid_cells().any(|(_, m)| is(m)),
        }
    }

    /// Ray in world cells → first solid local cell (same half-open, direction-aware
    /// rules as the world DDA). `t` is in world cells (rotation keeps lengths).
    pub fn raycast(&self, o: Vec3, d: Vec3, max_t: f32) -> Option<BodyHit> {
        self.raycast_where(o, d, max_t, blocks_ray)
    }

    /// Like [`Self::raycast`], stopping at the first cell whose material
    /// `stop` accepts (a tool that goes through leaves, say).
    pub fn raycast_where(&self, o: Vec3, d: Vec3, max_t: f32, stop: impl Fn(MaterialId) -> bool) -> Option<BodyHit> {
        let inv_rot = self.rot.inverse();
        let ol = inv_rot * (o - self.pos);
        let dl = inv_rot * d;
        let size = self.dims.as_vec3();
        let inv = Vec3::new(1.0 / dl.x, 1.0 / dl.y, 1.0 / dl.z);
        let (mut t0, mut t1, mut axis) = (f32::NEG_INFINITY, f32::INFINITY, usize::MAX);
        for a in 0..3 {
            if dl[a] == 0.0 {
                if ol[a] < 0.0 || ol[a] >= size[a] {
                    return None;
                }
                continue;
            }
            let ta = -ol[a] * inv[a];
            let tb = (size[a] - ol[a]) * inv[a];
            let (n, f) = (ta.min(tb), ta.max(tb));
            if n > t0 {
                t0 = n;
                axis = a;
            }
            t1 = t1.min(f);
        }
        let mut t = t0.max(0.0);
        if t1 < t || t > max_t {
            return None;
        }
        let step =
            IVec3::new(dl.x.signum() as i32 * (dl.x != 0.0) as i32, dl.y.signum() as i32 * (dl.y != 0.0) as i32, dl.z.signum() as i32 * (dl.z != 0.0) as i32);
        let p = ol + dl * t;
        let cell_at = |v: f32, s: i32| if s < 0 { v.ceil() as i32 - 1 } else { v.floor() as i32 };
        let mut c = IVec3::new(cell_at(p.x, step.x), cell_at(p.y, step.y), cell_at(p.z, step.z)).clamp(IVec3::ZERO, self.dims - IVec3::ONE);
        let mut n = IVec3::ZERO;
        if t0 > 0.0 && axis < 3 {
            n[axis] = -step[axis];
        }
        loop {
            let m = self.get(c);
            if stop(m) {
                return Some(BodyHit { t, local_cell: c, local_normal: n, normal: self.rot * n.as_vec3(), material: m });
            }
            let mut tm = Vec3::splat(f32::INFINITY);
            for a in 0..3 {
                if step[a] != 0 {
                    let b = (c[a] + (step[a] > 0) as i32) as f32;
                    tm[a] = (b - ol[a]) * inv[a];
                }
            }
            let mn = tm.min_element();
            if mn > max_t {
                return None;
            }
            t = mn;
            let mut first = true;
            for a in 0..3 {
                if tm[a] == mn {
                    c[a] += step[a];
                    if first {
                        n = IVec3::ZERO;
                        n[a] = -step[a];
                        first = false;
                    }
                }
            }
            if c.cmplt(IVec3::ZERO).any() || c.cmpge(self.dims).any() {
                return None;
            }
        }
    }

    /// Outline of a transverse cut through this local cell. It follows
    /// the long axis of the build, including when the hull is rolling.
    pub fn cross_section(&self, local: IVec3) -> (IVec3, IVec3, usize) {
        let axis = (0..3).max_by_key(|&i| self.dims[i]).unwrap();
        let mut lo = IVec3::ZERO;
        let mut hi = self.dims;
        lo[axis] = local[axis];
        hi[axis] = local[axis] + 1;
        (lo, hi, axis)
    }

    pub(crate) fn crosscut(&mut self, local: IVec3) -> Vec<(IVec3, MaterialId)> {
        if self.get(local) == AIR {
            return vec![];
        }
        let (lo, hi, _) = self.cross_section(local);
        self.remove_in(lo, hi - IVec3::ONE, |_, _| true)
    }

    /// One axe blow (see [`crate::field::hew`]). Where a trunk gives way, the
    /// leaves hanging across the break part with it.
    pub(crate) fn hew(&mut self, local: IVec3, dir: IVec3, bite: i32) -> Vec<(IVec3, MaterialId)> {
        let leaf = crate::material::is_foliage;
        if !crate::field::timber(self.get(local)) {
            return vec![];
        }
        // Colliders round to 10 cm. Anything narrower would wedge the halves.
        let gap = crate::RES * 5 / 4;
        let wood = |m| blocks_ray(m) && !leaf(m);
        let bits = |b: IVec3| {
            let o = b * 8;
            let inside = o.cmpge(IVec3::ZERO).all() && o.cmplt(self.dims).all();
            inside.then(|| self.cells.brick(o)).flatten().map_or([0; 8], |c| crate::bits::of(c, &wood))
        };
        let (mut cells, broke) = crate::field::hew::blow(&|p| wood(self.get(p)), bits, local, dir, bite, gap);
        if let Some((axis, at)) = broke {
            // Leaves in the gap of the break go with it, but only those
            // right beside the wood that the blow tore: a blade does not
            // slit a whole crown.
            let flatten = |mut c: IVec3| {
                c[axis] = 0;
                c
            };
            let torn: crate::fasthash::FastSet<IVec3> = cells.iter().map(|&c| flatten(c)).collect();
            let reach = crate::RES / 2;
            let (cut_lo, cut_hi) = cells.iter().fold((local, local), |(l, h), &c| (l.min(c), h.max(c)));
            let (mut lo, mut hi) = ((cut_lo - IVec3::splat(reach)).max(IVec3::ZERO), (cut_hi + IVec3::splat(reach + 1)).min(self.dims));
            lo[axis] = at.max(0);
            hi[axis] = (at + crate::RES / 2).min(self.dims[axis]);
            let beside = |c: IVec3| {
                let flat = flatten(c);
                (-reach..=reach).any(|u| {
                    (-reach..=reach).any(|v| {
                        let mut d = IVec3::ZERO;
                        d[(axis + 1) % 3] = u;
                        d[(axis + 2) % 3] = v;
                        torn.contains(&(flat + d))
                    })
                })
            };
            for z in lo.z..hi.z {
                for y in lo.y..hi.y {
                    for x in lo.x..hi.x {
                        let c = IVec3::new(x, y, z);
                        if leaf(self.cells.get(c)) && beside(c) {
                            cells.push(c);
                        }
                    }
                }
            }
        }
        cells.sort_unstable_by_key(|c| (c.z, c.y, c.x));
        let counted = self.known_moments().is_some();
        if cells.is_empty() {
            return vec![];
        }
        let skin = crate::field::hew::skin(&cells, &|p| self.get(p));
        let own = Arc::make_mut(&mut self.cells);
        for c in skin {
            let old = own.replace(c, crate::material::ids::HEARTWOOD);
            if counted {
                self.moments.entry(old).or_default().add_run(c, 1, -1.0);
                self.moments.entry(crate::material::ids::HEARTWOOD).or_default().add_run(c, 1, 1.0);
            }
        }
        let hits: Vec<_> = cells.into_iter().map(|c| (c, own.replace(c, AIR))).collect();
        self.solid -= hits.len();
        hits
    }

    /// Remove every cell whose centre lies in a world cell covered by `shape`
    /// (dig only). Returns the removed (local cell, material) pairs.
    pub fn carve(&mut self, shape: &EditShape) -> Vec<(IVec3, MaterialId)> {
        let (smin, smax) = shape.bounds();
        let (lo, hi) = self.world_aabb();
        if hi.cmplt(smin.as_vec3()).any() || lo.cmpge(smax.as_vec3()).any() {
            return vec![];
        }
        // only the local cells under the brush's box (its corners taken into
        // the body's frame), in storage order like a full scan
        let (wa, wb) = (smin.as_vec3(), (smax + IVec3::ONE).as_vec3());
        let (mut la, mut lb) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for k in 0..8 {
            let w = Vec3::new(if k & 1 == 0 { wa.x } else { wb.x }, if k & 2 == 0 { wa.y } else { wb.y }, if k & 4 == 0 { wa.z } else { wb.z });
            let l = self.to_local(w);
            la = la.min(l);
            lb = lb.max(l);
        }
        let lo = (la.floor().as_ivec3() - IVec3::ONE).max(IVec3::ZERO);
        let hi = (lb.ceil().as_ivec3() + IVec3::ONE).min(self.dims - IVec3::ONE);
        self.remove_in(lo, hi, |b, c| shape.contains(b.to_world(c.as_vec3() + Vec3::splat(0.5)).floor().as_ivec3()))
    }

    fn remove_in(&mut self, lo: IVec3, hi: IVec3, inside: impl Fn(&Self, IVec3) -> bool) -> Vec<(IVec3, MaterialId)> {
        let mut hits: Vec<(IVec3, MaterialId)> = vec![];
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let c = IVec3::new(x, y, z);
                    let m = self.cells.get(c);
                    if m != AIR && inside(self, c) {
                        hits.push((c, m));
                    }
                }
            }
        }
        if !hits.is_empty() {
            let cells = Arc::make_mut(&mut self.cells);
            hits.iter().for_each(|h| cells.set(h.0, AIR));
            self.solid -= hits.len();
        }
        hits
    }

    /// Face-connected parts of the current cells (deterministic scan order).
    pub fn components(&self) -> Vec<Vec<(IVec3, MaterialId)>> {
        let d = self.dims;
        let idx = |c: IVec3| (c.x + c.y * d.x + c.z * d.x * d.y) as usize;
        let mut seen = vec![false; self.cells.len()];
        let mut out = vec![];
        for (start, _) in self.solid_cells() {
            if seen[idx(start)] {
                continue;
            }
            seen[idx(start)] = true;
            let mut part = vec![];
            let mut stack = vec![start];
            while let Some(c) = stack.pop() {
                part.push((c, self.get(c)));
                for n in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                    let q = c + n;
                    if blocks_ray(self.get(q)) && !seen[idx(q)] {
                        seen[idx(q)] = true;
                        stack.push(q);
                    }
                }
            }
            part.sort_by_key(|(c, _)| (c.z, c.y, c.x));
            out.push(part);
        }
        out
    }

    /// Rebuild after `carve`: split into face-connected bodies. The largest part
    /// keeps this id; each part inherits the parent's rigid motion at its own COM:
    /// v_part = v + ω × (c_part − c)  (the parts inherit the motion).
    pub fn rebuild_parts(&self, motion: Motion, next_id: &mut u64) -> Vec<VoxelBody> {
        let mut parts = self.components();
        // largest first; stable so equal sizes keep scan order
        parts.sort_by_key(|p| std::cmp::Reverse(p.len()));
        let mut out = vec![];
        for (k, part) in parts.into_iter().enumerate() {
            let min = part.iter().fold(IVec3::MAX, |a, c| a.min(c.0));
            let max = part.iter().fold(IVec3::MIN, |a, c| a.max(c.0));
            let local: Vec<(IVec3, MaterialId)> = part.iter().map(|&(c, m)| (c - min, m)).collect();
            let id = if k == 0 {
                self.id
            } else {
                *next_id += 1;
                *next_id - 1
            };
            let mut b = VoxelBody::from_local(id, max - min + IVec3::ONE, &local, self.to_world(min.as_vec3()), self.rot);
            b.set_shape_revision(if k == 0 { self.revision + 1 } else { 1 });
            b.pattern = self.pattern + min;
            b.prev_pos = self.prev_pos + self.prev_rot * min.as_vec3();
            b.prev_rot = self.prev_rot;
            b.linvel = motion.at(b.com_world());
            b.angvel = motion.angvel;
            out.push(b);
        }
        out
    }

    /// Rebuild after `carve` removed `removed`: the same parts as
    /// [`VoxelBody::rebuild_parts`], found without walking the whole body.
    /// (But for something with leaves on it: those hold no wood together.)
    /// Every part touches the hole, so parts are grown from the solid cells
    /// next to it, all in turn; once at most one is still growing, the others
    /// are complete and that one is the rest of the body.
    pub fn rebuild_after_carve(&self, removed: &[(IVec3, MaterialId)], motion: Motion, next_id: &mut u64) -> Vec<VoxelBody> {
        self.clone().into_parts_after_carve(removed, motion, next_id)
    }

    pub(crate) fn into_parts_after_carve(self, removed: &[(IVec3, MaterialId)], motion: Motion, next_id: &mut u64) -> Vec<VoxelBody> {
        self.into_parts_on(removed, motion, next_id, 1)
    }

    /// [`Self::into_parts_after_carve`] with the grid of every part
    /// starting a multiple of `grid` cells from this body's (see
    /// [`Self::from_world_cells_on`]).
    pub(crate) fn into_parts_on(mut self, removed: &[(IVec3, MaterialId)], motion: Motion, next_id: &mut u64, grid: i32) -> Vec<VoxelBody> {
        // (a row of them at a time: a hard blow takes out a hundred thousand)
        let known = self.known_moments().is_some();
        let (mut runs, mut left) = (vec![], removed);
        while let Some(&(start, m)) = left.first() {
            let next = |(cell, x): &(&(IVec3, MaterialId), i32)| **cell == (start + IVec3::X * *x, m);
            let n = left.iter().zip(0..).take_while(next).count();
            if known {
                self.moments.get_mut(&m).expect("material in body").add_run(start, n, -1.0);
            }
            runs.push((start, n as u32));
            left = &left[n..];
        }
        let hole = CellSet::of_runs(&runs);
        self.into_parts_round(&hole, motion, next_id, grid)
    }

    /// The same for a hole that was taken out by the brick
    /// ([`Self::take_bricks`]).
    pub(crate) fn into_parts_round(self, hole: &CellSet, motion: Motion, next_id: &mut u64, grid: i32) -> Vec<VoxelBody> {
        if self.solid == 0 {
            return vec![];
        }
        let loose = if self.has_material(crate::material::is_foliage) {
            crate::support::round_a_hole_in_leaves(hole, |b| self.cells.mask(b), |b| self.wood(b))
        } else {
            crate::support::round_a_hole(hole, |b| self.cells.mask(b))
        };
        self.come_apart(hole, loose, motion, next_id, grid)
    }

    /// The cells in the brick at `b` (by its place among them) that are no
    /// leaves; none if it is outside the box.
    pub(crate) fn wood(&self, b: IVec3) -> Bits {
        self.cells.wood(b)
    }

    /// The same along a crack that runs through these cells of it and whose
    /// sides touch: none of them is lost ([`crate::support::along_a_crack`]).
    pub(crate) fn into_parts_shut(self, crack: &[(IVec3, MaterialId)], motion: Motion, next_id: &mut u64, grid: i32) -> Vec<VoxelBody> {
        let crack = CellSet::of_runs(&crack.iter().map(|c| (c.0, 1)).collect::<Vec<_>>());
        let loose = crate::support::along_a_crack(&crack, |b| self.cells.mask(b));
        if loose.is_empty() {
            return vec![self];
        }
        self.come_apart(&CellSet::default(), loose, motion, next_id, grid)
    }

    /// The `loose` pieces of it go, now that the cells of `hole` are gone.
    fn come_apart(self, hole: &CellSet, mut loose: Vec<CellSet>, motion: Motion, next_id: &mut u64, grid: i32) -> Vec<VoxelBody> {
        if self.solid == 0 {
            return vec![];
        }
        // largest first, then by the first cell in storage order
        loose.sort_by_cached_key(|p| (std::cmp::Reverse(p.len()), p.start().map(|c| (c.z, c.y, c.x))));
        let lost: usize = loose.iter().map(CellSet::len).sum();
        // The large remainder retains its coordinate system and allocation.
        // Physics and rendering can then apply the same local damage region.
        // Rebox substantial splits and small remnants to release empty space.
        let kept = self.solid - lost;
        if kept >= LARGE_PIECE && lost + hole.len() < kept / 2 && self.known_moments().is_some() {
            self.drop_parts(hole, &loose, motion, next_id, grid)
        } else {
            self.break_up(&loose, motion, next_id, grid)
        }
    }

    /// These parts leave this body, each as one of its own that goes on as this
    /// one moves. Their boxes start at a multiple of `grid` cells of this one's.
    fn part_with(&mut self, parts: &[Vec<(IVec3, Bits)>], motion: Motion, grid: i32) -> Vec<VoxelBody> {
        let out = crate::crew::share(parts, |part| {
            let (lo, hi) = crate::bits::span_of(part.iter().copied());
            let min = lo.div_euclid(IVec3::splat(grid)) * grid;
            let solid = part.iter().map(|p| count(&p.1)).sum();
            self.part(self.cells.only(part, min, hi + 1 - min), solid, min, motion)
        });
        self.solid -= out.iter().map(|b| b.solid).sum::<usize>();
        Arc::make_mut(&mut self.cells).clear_all(&parts.concat());
        out
    }

    /// The body of these cells of this one, in a box from `min` on.
    fn part(&self, cells: BodyCells, solid: usize, min: IVec3, motion: Motion) -> VoxelBody {
        let offset = min.as_vec3();
        let mut part = Self::from_grid(0, cells.dims(), cells, solid, self.to_world(offset), self.rot);
        part.pattern = self.pattern + min;
        part.prev_pos = self.prev_pos + self.prev_rot * offset;
        part.prev_rot = self.prev_rot;
        part.linvel = motion.at(part.com_world());
        part.angvel = motion.angvel;
        part
    }

    /// The `loose` parts leave as bodies of their own, and this one stays as
    /// it is without them (listed first).
    fn drop_parts(mut self, hole: &CellSet, loose: &[CellSet], motion: Motion, next_id: &mut u64, grid: i32) -> Vec<VoxelBody> {
        let mut parts = Vec::with_capacity(1 + loose.len());
        // Cells beside a cut can change colour with it.
        let (hole, loose): (_, Vec<_>) = (hole.sorted(), loose.iter().map(CellSet::sorted).collect());
        let cut = self.round(loose.iter().flatten().chain(&hole));
        for mut part in self.part_with(&loose, motion, grid) {
            add_moments(&mut self.moments, &shifted(&part.moments, part.pattern - self.pattern), -1.0);
            part.id = *next_id;
            *next_id += 1;
            parts.push(part);
        }
        self.mass = mass_of(&self.moments);
        self.was_cut(cut);
        self.linvel = motion.at(self.com_world());
        self.angvel = motion.angvel;
        self.is_put_down();
        parts.insert(0, self);
        parts
    }

    /// The bricks that these cells of it are in or beside, in their order.
    fn round<'a>(&self, cells: impl Iterator<Item = &'a (IVec3, Bits)>) -> Vec<IVec3> {
        let nb = self.cells.extent();
        let mut seen = vec![0u64; (nb.element_product() as usize).div_ceil(64)];
        for (b, own) in cells {
            let (lo, hi) = beside(*b, own);
            let (lo, hi) = (lo.max(IVec3::ZERO), hi.min(nb - 1));
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for k in (lo.x..=hi.x).map(|x| (x + nb.x * (y + nb.y * z)) as usize) {
                        seen[k / 64] |= 1 << (k % 64);
                    }
                }
            }
        }
        let mut out = vec![];
        for (k, mut w) in seen.into_iter().enumerate() {
            while w != 0 {
                let i = (64 * k) as i32 + w.trailing_zeros() as i32;
                out.push(IVec3::new(i % nb.x, i / nb.x % nb.y, i / nb.x / nb.y));
                w &= w - 1;
            }
        }
        out
    }

    /// It is loose, and has lain nowhere yet.
    pub(crate) fn is_put_down(&mut self) {
        self.sleeping = false;
        self.bedded = None;
        self.lie_here();
    }

    /// Something was taken out of these bricks, or beside them, and that is
    /// all: it is at another revision now.
    pub(crate) fn was_cut(&mut self, bricks: Vec<IVec3>) {
        self.cuts.note(self.revision, bricks, false);
        self.set_shape_revision(self.revision + 1);
    }

    /// Was something taken out of it since `revision`, and nothing else done?
    /// (However often: twice in a tick, or in a few ticks that nobody looked
    /// at it. A tree that comes down loses leaves and limbs in turn.)
    pub(crate) fn only_cut_since(&self, revision: u64) -> bool {
        self.cuts.since(revision, self.revision).is_some()
    }

    /// The bricks that changed since `revision`, if that is all that did.
    pub(crate) fn cut_since(&self, revision: u64) -> Option<Cow<'_, [IVec3]>> {
        self.cuts.since(revision, self.revision).map(Past::bricks)
    }

    /// Has it only lost leaves since `revision`?
    pub(crate) fn only_shed_since(&self, revision: u64) -> bool {
        self.cuts.since(revision, self.revision).is_some_and(|all| all.iter().all(|c| c.leaves))
    }

    /// The bricks that lost leaves since `revision`, if that is all that
    /// happened to it.
    pub(crate) fn shed_since(&self, revision: u64) -> Option<Cow<'_, [IVec3]>> {
        self.cut_since(revision).filter(|_| self.only_shed_since(revision))
    }

    /// Every part becomes a body in a box of its own, the largest first under
    /// this body's id.
    fn break_up(mut self, loose: &[CellSet], motion: Motion, next_id: &mut u64, grid: i32) -> Vec<VoxelBody> {
        let first = |c: Option<IVec3>| c.map(|c| (c.z, c.y, c.x));
        let sorted: Vec<_> = loose.iter().map(CellSet::sorted).collect();
        let mut parts: Vec<_> = loose.iter().map(|part| first(part.start())).zip(self.part_with(&sorted, motion, grid)).collect();
        // what is left in the old cells, cropped (kept in the original
        // allocation where it still fills the box)
        let (lo, hi) = crate::bits::span_of(self.cells.masks());
        let start = first(crate::bits::start_of(self.cells.masks()));
        let min = lo.div_euclid(IVec3::splat(grid)) * grid;
        let size = hi + 1 - min;
        let cells = std::mem::take(&mut self.cells);
        let cells = if min == IVec3::ZERO && size == self.dims { Arc::unwrap_or_clone(cells) } else { cells.crop(min, size) };
        parts.push((start, self.part(cells, self.solid, min, motion)));
        parts.sort_by_key(|(first, b)| (std::cmp::Reverse(b.solid), *first));
        for (k, (_, b)) in parts.iter_mut().enumerate() {
            b.id = self.id;
            if k > 0 {
                b.id = *next_id;
                *next_id += 1;
            }
            b.set_shape_revision(if k == 0 { self.revision + 1 } else { 1 });
        }
        parts.into_iter().map(|(_, b)| b).collect()
    }

    /// How far the end of it that went furthest is from where it lay, cells.
    fn strayed(&self) -> f32 {
        let far = self.mass.com.max(self.dims.as_vec3() - self.mass.com).length();
        (self.com_world() - self.lay.middle).length() + 2.0 * (self.lay.turn.inverse() * self.rot).xyz().length() * far
    }

    /// Has it got away from where it lay? Then it may lie here from now on.
    pub(crate) fn strays(&mut self) -> bool {
        let strays = !self.sleeping && self.strayed() * VOXEL_M > STRAYS_M;
        if strays {
            self.lie_here();
        }
        self.lay.ticks = self.lay.ticks.saturating_add(1);
        strays
    }

    pub(crate) fn lie_here(&mut self) {
        self.lay = Lay { middle: self.com_world(), turn: self.rot, ticks: 0 };
    }

    /// Engine-side hash input (shape + quantised pose).
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ self.id;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100_0000_01b3);
        };
        mix(self.solid as u64);
        mix(self.revision);
        for v in [self.pos.x, self.pos.y, self.pos.z, self.rot.x, self.rot.y, self.rot.z, self.rot.w] {
            mix(v.to_bits() as u64);
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::{AIR, BRICK, *};
    use crate::scene::{block, dm};
    use crate::RES;

    fn cube(n: i32, m: MaterialId) -> Vec<(IVec3, MaterialId)> {
        block(IVec3::splat(n), m)
    }

    /// A tree that comes down loses leaves several times between two looks at
    /// it, and limbs in between: its collider, its picture and the water need
    /// only go over the bricks that changed. (Each of them was made anew at
    /// every tick.)
    #[test]
    fn what_was_taken_out_is_known_however_often_it_was() {
        let trunk = block(IVec3::new(8, 64, 8), LOG);
        let crown = block(IVec3::new(48, 24, 48), LEAVES).into_iter().map(|(c, m)| (c + IVec3::new(8, 40, 0), m));
        let mut b = VoxelBody::from_world_cells(1, &trunk.into_iter().chain(crown).collect::<Vec<_>>());
        let was = b.revision;
        b.lose_leaves(|q| q.x == 2);
        b.lose_leaves(|q| q.x == 4);
        assert!(b.only_shed_since(was) && b.only_cut_since(was));
        let mut bricks: Vec<_> = b.shed_since(was).expect("it only lost leaves").iter().map(|q| q.x).collect();
        bricks.sort_unstable();
        bricks.dedup();
        assert_eq!(bricks, [2, 4]);
        let cut = b.revision;
        let foot = [(IVec3::ZERO, LOG)];
        b.take_cells(&foot);
        let motion = b.motion();
        let mut b = b.into_parts_after_carve(&foot, motion, &mut 2).swap_remove(0);
        b.lose_leaves(|q| q.x == 5);
        assert!(!b.only_shed_since(was) && !b.only_shed_since(cut) && b.only_cut_since(was));
        assert!(b.cut_since(was).expect("it was only cut").contains(&IVec3::ZERO));
        assert!(b.only_shed_since(b.revision - 1) && b.cut_since(b.revision + 1).is_none());
    }

    /// What shuffles between its neighbours goes nowhere, and what creeps away
    /// does: that is told in metres, however small the cells are.
    #[test]
    fn what_shuffles_in_its_place_lies_there() {
        let cells: Vec<_> = (0..64).map(|k| (IVec3::new(k % 4, k / 4 % 4, k / 16), crate::material::ids::BRICK)).collect();
        let after = |by: &dyn Fn(u32) -> f32| {
            let mut b = VoxelBody::from_world_cells(1, &cells);
            b.sleeping = false;
            b.lie_here();
            let x = b.pos.x;
            for t in 0..60 {
                b.pos.x = x + by(t) / VOXEL_M;
                b.strays();
            }
            b.lay.ticks
        };
        assert_eq!(after(&|t| if t % 20 < 10 { 0.0 } else { 0.02 }), 60, "it goes to and fro by 2 cm");
        assert!(after(&|t| t as f32 * 0.005) < 10, "it goes on by 5 mm a tick");
    }

    /// 1 m³ homogeneous bodies of 600 and 1000 kg/m³ weigh 600 and 1000 kg (±0.1 %).
    #[test]
    fn density_gives_mass() {
        for rho in [600.0f32, 1000.0] {
            let mp = mass_properties(cube(10 * RES, STONE).into_iter(), |_| rho);
            assert!((mp.mass_kg - rho).abs() <= rho * 0.001, "{} vs {rho}", mp.mass_kg);
            assert!((mp.com - Vec3::splat(5.0 * RES as f32)).length() < 1e-3);
            // solid cube inertia M a²/6 about its centre, a = 1 m
            let i = rho / 6.0;
            for a in 0..3 {
                assert!((mp.inertia.col(a)[a] - i).abs() <= i * 0.001, "{:?}", mp.inertia);
            }
        }
        // catalog materials: planks 600 kg/m³
        let b = VoxelBody::from_local(1, dm(10, 10, 10), &cube(10 * RES, PLANKS), Vec3::ZERO, Quat::IDENTITY);
        assert!((b.mass.mass_kg - 600.0).abs() < 0.6);
    }

    /// Mixed materials: COM shifts towards the dense half.
    #[test]
    fn mixed_material_com() {
        let mut cells = cube(10 * RES, PLANKS);
        for c in cells.iter_mut() {
            if c.0.x >= 5 * RES {
                c.1 = STONE;
            }
        }
        let mp = mass_properties(cells.into_iter(), density);
        // halves at x = 2.5 and 7.5 dm with masses 300 and 1300 kg
        let expect = (2.5 * 300.0 + 7.5 * 1300.0) / 1600.0 * RES as f32;
        assert!((mp.mass_kg - 1600.0).abs() < 1.0);
        assert!((mp.com.x - expect).abs() < 1e-2, "{} vs {expect}", mp.com.x);
    }

    /// Body raycast agrees with a brute-force point march, also when rotated.
    #[test]
    fn rotated_raycast_hits_expected_cell() {
        // L shape
        let mut cells = vec![];
        for x in 0..6 {
            cells.push((IVec3::new(x, 0, 0), BRICK));
        }
        for y in 1..4 {
            cells.push((IVec3::new(0, y, 0), BRICK));
        }
        let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let b = VoxelBody::from_local(1, IVec3::new(6, 4, 1), &cells, Vec3::new(10.0, 0.0, 10.0), rot);
        // local (3.5, 0.5, 0.5) → world
        let target = b.to_world(Vec3::new(3.5, 0.5, 0.5));
        let o = target + Vec3::new(0.0, 20.0, 0.0);
        let h = b.raycast(o, Vec3::NEG_Y, 100.0).expect("hit");
        assert_eq!(h.local_cell, IVec3::new(3, 0, 0));
        assert!((h.t - 19.5).abs() < 1e-3, "{}", h.t);
        assert!((h.normal - Vec3::Y).length() < 1e-5);
    }

    /// Carving splits a bar in two; momentum of the remaining mass is preserved.
    #[test]
    fn carve_split_keeps_momentum() {
        let cells: Vec<(IVec3, MaterialId)> = (0..20).map(|x| (IVec3::new(x, 0, 0), PLANKS)).collect();
        let mut b = VoxelBody::from_local(7, IVec3::new(20, 1, 1), &cells, Vec3::new(5.0, 5.0, 5.0), Quat::IDENTITY);
        b.linvel = Vec3::new(1.0, 0.0, 0.0);
        b.angvel = Vec3::new(0.0, 3.0, 0.0);
        let motion = b.motion();
        let removed = b.carve(&EditShape::Cell(IVec3::new(5 + 8, 5, 5)));
        assert_eq!(removed.len(), 1);
        // reference: momentum of the remaining material under the parent's motion
        let p_ref: Vec3 = b.solid_cells().map(|(c, m)| motion.at(b.to_world(c.as_vec3() + Vec3::splat(0.5))) * density(m) * crate::VOXEL_M.powi(3)).sum();
        let mut next = 100;
        let parts = b.rebuild_parts(motion, &mut next);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].id, 7);
        assert_eq!(parts[1].id, 100);
        let p: Vec3 = parts.iter().map(|q| q.linvel * q.mass.mass_kg).sum();
        assert!((p - p_ref).length() <= p_ref.length() * 0.01, "{p} vs {p_ref}");
    }

    /// A limb that only hangs in the leaves of the tree it was cut off comes
    /// loose, and takes those round it along.
    #[test]
    fn leaves_hold_no_limb() {
        let mut cells = vec![];
        let mut fill = |lo: IVec3, hi: IVec3, m| {
            for z in lo.z..hi.z {
                for y in lo.y..hi.y {
                    cells.extend((lo.x..hi.x).map(|x| (IVec3::new(x, y, z), m)));
                }
            }
        };
        // a trunk, a limb that reaches out from it, and leaves all along both
        fill(IVec3::new(0, 0, 24), IVec3::new(16, 64, 40), LOG);
        fill(IVec3::new(16, 32, 28), IVec3::new(112, 36, 32), LOG);
        fill(IVec3::new(16, 36, 24), IVec3::new(112, 48, 40), LEAVES);
        fill(IVec3::new(16, 24, 24), IVec3::new(112, 32, 40), LEAVES);
        let b = VoxelBody::from_local(1, IVec3::new(112, 64, 64), &cells, Vec3::ZERO, Quat::IDENTITY);
        let (mut b, whole) = (b.clone(), b.solid);
        let cut: Vec<_> = b.solid_cells().filter(|(c, m)| *m == LOG && (40..44).contains(&c.x)).collect();
        b.take_cells(&cut);
        let parts = b.into_parts_on(&cut, Motion::default(), &mut 10, 1);
        assert_eq!(parts.len(), 2, "{:?}", parts.iter().map(|p| p.solid).collect::<Vec<_>>());
        assert_eq!(parts.iter().map(|p| p.solid).sum::<usize>(), whole - cut.len());
        let of = |p: &VoxelBody, m| p.solid_cells().filter(|c| c.1 == m).count();
        let limb = parts.iter().find(|p| of(p, LOG) == 68 * 16).expect("the limb beyond the cut");
        assert!(of(limb, LEAVES) > 60 * 20 * 16, "its leaves go with it: {}", of(limb, LEAVES));
    }

    /// Digging into a body: the quick rebuild gives exactly the bodies the
    /// full search gives, through holes, cuts in two and crumbs.
    #[test]
    fn quick_rebuild_matches_the_full_search() {
        // a trunk with side branches and a lump on top
        let mut cells = vec![];
        for y in 0..30 {
            for z in 0..4 {
                for x in 0..4 {
                    cells.push((IVec3::new(x + 8, y, z + 8), LOG));
                }
            }
        }
        for k in 0..6 {
            let y = 6 + k * 4;
            for t in 0..8 {
                let x = if k % 2 == 0 { 12 + t } else { 7 - t };
                cells.push((IVec3::new(x, y, 9), LOG));
                cells.push((IVec3::new(x, y + 1, 9), PLANKS));
            }
        }
        for z in 0..20 {
            for y in 30..36 {
                for x in 0..20 {
                    if (x * 7 + y * 13 + z * 5) % 11 != 0 {
                        cells.push((IVec3::new(x, y, z), PLANKS));
                    }
                }
            }
        }
        let mut b =
            VoxelBody::from_local(5, IVec3::new(20, 36, 20), &cells, Vec3::new(3.0, 50.0, -4.0), Quat::from_rotation_y(0.4) * Quat::from_rotation_x(0.2));
        b.linvel = Vec3::new(0.5, -1.0, 0.2);
        b.angvel = Vec3::new(0.0, 0.3, 0.1);
        // a body is always in one piece
        let mut b = b.rebuild_parts(b.motion(), &mut 50).remove(0);
        assert!(b.solid > 2000);
        let mut rng = crate::rng::Rng::new(7);
        let (mut quick, mut full) = (0, 0);
        for step in 0..300 {
            let c = b.to_world(Vec3::new(rng.f32() * b.dims.x as f32, rng.f32() * b.dims.y as f32, rng.f32() * b.dims.z as f32));
            let shape = EditShape::Sphere { center: c.floor().as_ivec3(), radius: 1.0 + rng.f32() * 3.0 };
            let mut a = b.clone();
            let motion = b.motion();
            let removed = a.carve(&shape);
            // the old way: every cell tested
            let mut old = b.clone();
            let hits: Vec<(IVec3, MaterialId)> =
                old.solid_cells().filter(|&(c, _)| shape.contains(old.to_world(c.as_vec3() + Vec3::splat(0.5)).floor().as_ivec3())).collect();
            assert_eq!(removed, hits, "step {step}: the same cells carved");
            for &(c, _) in &hits {
                Arc::make_mut(&mut old.cells).set(c, crate::world::AIR);
            }
            old.solid -= hits.len();
            if removed.is_empty() {
                continue;
            }
            assert_eq!(
                a.solid,
                a.cells.iter().filter(|&m| m != crate::world::AIR).count(),
                "step {step}: solid count after carve, b {} real {}",
                b.solid,
                b.cells.iter().filter(|&m| m != crate::world::AIR).count()
            );
            assert_eq!(old.cells, a.cells, "step {step}: carved cells differ");
            let (mut n1, mut n2) = (100, 100);
            let p1 = a.rebuild_after_carve(&removed, motion, &mut n1);
            // on the grid of the whole they are the same, in other boxes
            for (x, y) in a.clone().into_parts_on(&removed, motion, &mut 100, RES).iter().zip(&p1) {
                assert_eq!((x.id, x.solid, x.pattern.rem_euclid(IVec3::splat(RES))), (y.id, y.solid, a.pattern.rem_euclid(IVec3::splat(RES))));
                assert!(x.solid_cells().map(|(c, m)| (c + x.pattern, m)).eq(y.solid_cells().map(|(c, m)| (c + y.pattern, m))), "step {step}");
                assert_eq!(x.solid, x.cells.masks().map(|m| count(&m.1)).sum::<usize>());
            }
            let p2 = old.rebuild_parts(motion, &mut n2);
            assert_eq!(
                p1.len(),
                p2.len(),
                "step {step}: sizes {:?} vs {:?}, removed {}",
                p1.iter().map(|p| p.solid).collect::<Vec<_>>(),
                p2.iter().map(|p| p.solid).collect::<Vec<_>>(),
                removed.len()
            );
            assert_eq!(n1, n2);
            for (x, y) in p1.iter().zip(&p2) {
                assert_eq!(
                    (x.id, x.dims, x.solid, x.revision, x.pattern),
                    (y.id, y.dims, y.solid, y.revision, y.pattern),
                    "step {step}: {:?} vs {:?}",
                    p1.iter().map(|p| p.solid).collect::<Vec<_>>(),
                    p2.iter().map(|p| p.solid).collect::<Vec<_>>()
                );
                assert_eq!(x.cells, y.cells);
                assert_eq!((x.pos, x.prev_pos, x.linvel, x.angvel), (y.pos, y.prev_pos, y.linvel, y.angvel));
                assert_eq!((x.mass.mass_kg, x.mass.com, x.mass.inertia), (y.mass.mass_kg, y.mass.com, y.mass.inertia));
            }
            if p1.len() > 1 {
                full += 1;
            } else {
                quick += 1;
            }
            // carry on with the largest part
            let Some(next) = p1.into_iter().next() else { break };
            if next.solid < 50 {
                break;
            }
            b = next;
        }
        assert!(quick > 10 && full > 0, "both kinds were seen ({quick} whole, {full} split)");
    }

    #[test]
    fn a_wide_crown_tips_on_a_narrow_trunk() {
        // a stem 2 m tall under a crown wider than that, one cell thick
        let (h, w) = (20 * RES, 30 * RES);
        let mut cells: Vec<_> = (0..h).map(|y| (IVec3::new(w / 2, y, 0), LOG)).collect();
        cells.extend((0..w).map(|x| (IVec3::new(x, h, 0), LEAVES)));
        let tree = VoxelBody::from_world_cells(3, &cells);
        assert!(tree.dims.x > tree.dims.y);
        assert!(tree.felling_tip().0.length() > 0.0);
        cells.extend((0..w).filter(|&x| x != w / 2).map(|x| (IVec3::new(x, 0, 0), LOG)));
        assert_eq!(VoxelBody::from_world_cells(3, &cells).felling_tip(), (Vec3::ZERO, Vec3::ZERO));
    }

    /// A tower of brick with a post of logs in its doorway is no tree, and
    /// neither is one of logs that is hollow.
    #[test]
    fn what_is_built_is_not_felled() {
        let (w, h) = (12 * RES, 25 * RES);
        let tower = |wall: MaterialId, core: MaterialId| {
            let edge = |x: i32, z: i32| x.min(z) == 0 || x.max(z) == w - 1;
            let level: Vec<_> = (0..w * w).map(|i| (i % w, i / w)).filter(|&(x, z)| edge(x, z) || core != AIR).collect();
            let of = |x: i32, z: i32| if x < RES && z == 0 { LOG } else { [core, wall][edge(x, z) as usize] };
            let cells: Vec<_> = (0..h).flat_map(|y| level.iter().map(move |&(x, z)| (IVec3::new(x, y, z), of(x, z)))).collect();
            VoxelBody::from_world_cells(3, &cells).felling_tip()
        };
        assert_eq!(tower(BRICK, AIR), (Vec3::ZERO, Vec3::ZERO));
        assert_eq!(tower(LOG, AIR), (Vec3::ZERO, Vec3::ZERO));
        assert!(tower(LOG, LOG).0.length() > 0.0, "a trunk as thick and as tall is a tree");
    }

    #[test]
    fn fresh_wood_in_a_large_body_keeps_its_mass_right() {
        let mut log = VoxelBody::from_world_cells(1, &cube(40, LOG));
        for n in 0..3 {
            let motion = log.motion();
            let face = (0..40).map(|x| IVec3::new(x, 20, 20)).find(|&c| blocks_ray(log.get(c))).unwrap();
            let gone = log.hew(face, IVec3::X * 64, 3);
            assert!(!gone.is_empty());
            log = log.into_parts_after_carve(&gone, motion, &mut 9).swap_remove(0);
            assert!(log.solid_cells().any(|c| c.1 == crate::material::ids::HEARTWOOD), "blow {n} shows no fresh wood");
            let whole = mass_properties(log.solid_cells(), density);
            assert!((log.mass.mass_kg / whole.mass_kg - 1.0).abs() < 1e-4, "{} {}", log.mass.mass_kg, whole.mass_kg);
            assert!((log.mass.com - whole.com).length() < 1e-3);
        }
    }

    /// A piece taken out of the world by the brick is the one its cells
    /// make, and what a large one knows of its materials stays right while
    /// it sheds leaves, chars and is cut.
    #[test]
    fn a_large_piece_keeps_its_books() {
        use crate::material::ids::LEAVES;
        let mut world = World::with_chunks(IVec3::new(2, 3, 2));
        world.fill_box(IVec3::new(21, 9, 19), IVec3::new(33, 90, 34), LOG);
        world.fill_box(IVec3::new(3, 60, 5), IVec3::new(21, 91, 52), LEAVES);
        let part: Vec<(IVec3, MaterialId)> =
            (0..64 * 96 * 64).map(|i| IVec3::new(i % 64, i / 64 % 96, i / (64 * 96))).map(|c| (c, world.material(c))).filter(|c| c.1 != 0).collect();
        let runs: Vec<(IVec3, u32)> = part.iter().map(|c| (c.0, 1)).collect();
        let mut b = VoxelBody::from_bricks(4, &world, &crate::support::CellSet::of_runs(&runs).sorted());
        let by_cell = VoxelBody::from_world_cells_on(4, &part, crate::world::BRICK);
        assert_eq!((b.pos, b.dims, b.solid), (by_cell.pos, by_cell.dims, by_cell.solid));
        assert!(b.solid_cells().eq(by_cell.solid_cells()) && b.solid > LARGE_PIECE);
        let right = |b: &VoxelBody, when: &str| {
            let mut cells = HashMap::new();
            b.solid_cells().for_each(|(_, m)| *cells.entry(m).or_insert(0) += 1);
            assert!(b.known_moments().is_some(), "{when}");
            assert_eq!((b.material_counts(), b.solid), (cells, b.solid_cells().count()), "{when}");
            assert_eq!((b.has_material(|m| m == LEAVES), b.has_material(|m| m == STONE)), (true, false), "{when}");
            let mass = mass_properties(b.solid_cells(), density);
            assert!((b.mass.mass_kg / mass.mass_kg - 1.0).abs() < 1e-4 && (b.mass.com - mass.com).length() < 1e-3, "{when}");
        };
        right(&b, "as it came");
        let leaves: Vec<(IVec3, u32)> = b.solid_cells().filter(|&(c, m)| m == LEAVES && (c.x + c.y * c.z) % 5 == 0).map(|c| (c.0, 1)).collect();
        b.drop_cells(&crate::support::CellSet::of_runs(&leaves).sorted());
        right(&b, "without some leaves");
        let bark: Vec<IVec3> = b.solid_cells().filter(|&(c, m)| m == LOG && c.y < 30).map(|c| c.0).collect();
        b.char_cells(&bark);
        right(&b, "charred");
        let motion = b.motion();
        let gone = b.carve(&EditShape::Sphere { center: IVec3::new(12, 70, 20), radius: 7.0 });
        assert!(!gone.is_empty());
        let b = b.into_parts_after_carve(&gone, motion, &mut 9).swap_remove(0);
        right(&b, "cut");
    }

    /// A wall that comes loose takes the push of every blow that cut it from
    /// its foot. Together they drive it no faster than one of them could: 13
    /// used to send it over itself. One from the other side turns it round.
    #[test]
    fn many_blows_drive_a_wall_no_faster_than_one() {
        let (m, most) = (1.0 / VOXEL_M, 2.0);
        let size = (Vec3::new(2.0, 1.8, 0.15) * m).round().as_ivec3();
        let cells = (0..size.x * size.y * size.z).map(|i| IVec3::new(i % size.x, i / size.x % size.y, i / size.x / size.y));
        let mut wall = VoxelBody::from_world_cells(1, &cells.map(|c| (c, PLANKS)).collect::<Vec<_>>());
        let foot = |b: &VoxelBody, k: i32| b.com_world() + Vec3::new(k as f32 * 0.1, -0.85, 0.0) * m;
        let speed = |b: &VoxelBody, k: i32| (b.linvel + b.angvel.cross((foot(b, k) - b.com_world()) * VOXEL_M)).z;
        let mut took = vec![];
        for k in -6..7 {
            took.push(wall.knock(foot(&wall, k), Vec3::Z, 316.0, 0.0, most));
            assert!(speed(&wall, k) < most + 1e-3, "blow {k} drives it at {} m/s", speed(&wall, k));
        }
        assert!(took[0] > 50.0 && took.iter().sum::<f32>() < 316.0, "{took:?} N s");
        assert!(wall.angvel.length() < 3.0, "it turns with {} rad/s", wall.angvel);
        let back = wall.knock(foot(&wall, 0), -Vec3::Z, 1000.0, 0.0, most);
        assert!(back > 0.0 && (speed(&wall, 0) + most).abs() < 1e-3, "it goes at {} m/s", speed(&wall, 0));
    }

    /// A crack that goes through with steps in it and that nothing holds open
    /// takes no cell of the body away: the two sides fit. Where it does not go
    /// all through nothing happens to the body.
    #[test]
    fn a_closed_crack_parts_a_body_and_takes_nothing_from_it() {
        use crate::material::ids::BRICK as M;
        let cells: Vec<_> = (0..40 * 40 * 24).map(|i| (IVec3::new(i % 40, i / 40 % 40, i / 1600), M)).collect();
        let whole = VoxelBody::from_world_cells(1, &cells);
        let crack = |to: i32| {
            let step = |x: i32| 19 + 3 * (x / 8 % 2);
            // (with the risers between the steps)
            let runs = |x: i32| if x % 8 == 0 && x > 0 { step(x).min(step(x - 1))..=step(x).max(step(x - 1)) } else { step(x)..=step(x) };
            let mut all: Vec<_> = (0..to).flat_map(|x| runs(x).flat_map(move |y| (0..24).map(move |z| (IVec3::new(x, y, z), M)))).collect();
            all.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
            all
        };
        let mut next = 2;
        let parts = whole.clone().into_parts_shut(&crack(40), whole.motion(), &mut next, crate::RES);
        assert_eq!((parts.len(), next), (2, 3));
        assert_eq!(parts.iter().map(|p| p.solid).sum::<usize>(), whole.solid);
        let kg: f32 = parts.iter().map(|p| p.mass.mass_kg).sum();
        assert!((kg - whole.mass.mass_kg).abs() < 1e-3 * kg, "{kg}");
        // no brick is half of the one and half of the other
        let halves = |p: &VoxelBody| {
            p.cells.bricks().filter(|(_, b)| count(&crate::bits::filled(b)) == 256).map(|(q, _)| q + p.pattern / crate::world::BRICK).collect::<Vec<_>>()
        };
        let (one, two) = (halves(&parts[0]), halves(&parts[1]));
        assert!(!one.iter().any(|q| two.contains(q)), "{one:?} {two:?}");
        // every cell is where it was, in one of them
        let mut now: Vec<_> = parts.iter().flat_map(|p| p.solid_cells().map(|(c, m)| (c + p.pattern, m))).collect();
        now.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
        let mut was: Vec<_> = whole.solid_cells().map(|(c, m)| (c + whole.pattern, m)).collect();
        was.sort_unstable_by_key(|(p, _)| (p.z, p.y, p.x));
        assert_eq!(now, was);

        let parts = whole.clone().into_parts_shut(&crack(20), whole.motion(), &mut next, crate::RES);
        assert_eq!((parts.len(), parts[0].solid, parts[0].revision), (1, whole.solid, whole.revision));
    }

    /// The appearance anchor follows the material: after a turn, a move and a
    /// split, every cell of every part sits at the same pattern cell as before.
    #[test]
    fn split_parts_keep_the_pattern() {
        let cells: Vec<(IVec3, MaterialId)> = (0..12).flat_map(|x| (0..3).map(move |y| (IVec3::new(x, y, 1), if y == 0 { STONE } else { PLANKS }))).collect();
        let mut b = VoxelBody::from_local(3, IVec3::new(12, 3, 3), &cells, Vec3::new(40.0, 7.0, -9.0), Quat::IDENTITY);
        let anchor = b.pattern;
        assert_eq!(anchor, IVec3::new(40, 7, -9));
        // falls and turns: the anchor does not move with the pose
        b.pos += Vec3::new(3.3, -5.1, 0.7);
        b.rot = Quat::from_rotation_z(0.6) * Quat::from_rotation_x(-0.3);
        let before: Vec<(IVec3, MaterialId)> = b.solid_cells().map(|(c, m)| (b.pattern + c, m)).collect();
        // cut a column through the middle (local x = 5) in world space
        let mid = b.to_world(Vec3::new(5.5, 1.5, 1.5)).floor().as_ivec3();
        let mut removed = vec![];
        for d in -3..=3 {
            for e in -3..=3 {
                for f in -3..=3 {
                    let w = mid + IVec3::new(d, e, f);
                    if b.to_local(w.as_vec3() + Vec3::splat(0.5)).x.floor() as i32 == 5 {
                        removed.extend(b.carve(&EditShape::Cell(w)));
                    }
                }
            }
        }
        assert!(!removed.is_empty());
        let mut next = 10;
        let parts = b.rebuild_parts(b.motion(), &mut next);
        assert_eq!(parts.len(), 2, "the bar splits in two");
        let mut after = 0;
        for p in &parts {
            for (c, m) in p.solid_cells() {
                assert!(before.contains(&(p.pattern + c, m)), "cell {c} of body {} moved in the pattern", p.id);
                after += 1;
            }
        }
        assert_eq!(after + removed.len(), before.len());
    }
}
