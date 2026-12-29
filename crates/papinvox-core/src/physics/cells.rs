//! What is made of cells, to the solver: shapes that know which of their cells
//! are at the surface, and the contacts between two of them.
//!
//! The contacts are those that the stock dispatcher finds, by its own rules:
//! corners and edges of one shape against the faces, edges and corners of the
//! other, each cell taken for a block that goes on as far as its neighbours
//! do, so that nothing catches on the seams between cells. But it goes
//! through all the cells in the box that the two share, for a tower that lies
//! on the ground the whole tower, and searches a tree for what is round every
//! corner. Here the surface is kept as bits, 8³ cells to a block: what has no
//! block of the other near is passed over at once, and only the cells that
//! touch are looked at.
//!
//! One thing it gets wrong. In an inner corner a cell has neighbours on two
//! sides and nothing where those meet, and its block fills that as well. Where
//! two shapes fit into each other, tooth by tooth, like the two sides of a
//! crack, each tooth is a whole cell deep in such a block, and they are driven
//! apart by that much. So a deep contact only counts where both have a cell
//! ([`both_are`]).

use crate::fasthash::{FastMap, FastSet};
use crate::world::BRICK;
use glam::{IVec3, Vec3};
use rapier3d::geometry::{ContactData, ContactManifold, ContactManifoldData};
use rapier3d::parry::bounding_volume::{Aabb, BoundingSphere, BoundingVolume};
use rapier3d::parry::mass_properties::MassProperties;
use rapier3d::parry::query::{DefaultQueryDispatcher, PersistentQueryDispatcher, PointProjection, PointQuery, Ray, RayCast, RayIntersection};
use rapier3d::parry::shape::{AxisMask, Cuboid, FeatureId, Shape, ShapeType, SupportMap, TypedShape, VoxelState, VoxelType, Voxels};
use rapier3d::prelude::Pose;

/// A bit for each cell of a block, x first, a word for each z.
type Bits = [u64; BRICK as usize];

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Block {
    /// The cells that something can touch, and those of them at an edge or a
    /// corner.
    surface: Bits,
    corners: Bits,
}

/// Cells that things collide with.
#[derive(Clone)]
pub(super) struct Cells {
    voxels: Voxels,
    blocks: FastMap<IVec3, Block>,
    /// How many there are.
    count: usize,
}

/// One of them.
#[derive(Clone, Copy)]
struct Cell {
    at: IVec3,
    centre: Vec3,
    state: VoxelState,
}

impl Cells {
    pub fn new(size: f32, cells: &[IVec3]) -> Self {
        let voxels = Voxels::new(Vec3::splat(size), cells);
        let count = voxels.voxels().filter(|v| !v.state.is_empty()).count();
        let mut all = Self { voxels, blocks: FastMap::default(), count };
        all.note(cells.iter().map(|c| home(*c)).collect());
        all
    }

    pub fn voxels(&self) -> &Voxels {
        &self.voxels
    }

    pub fn has(&self, cell: IVec3) -> bool {
        self.voxels.voxel_state(cell).is_some_and(|s| !s.is_empty())
    }

    /// Cubic metres.
    pub fn volume(&self) -> f32 {
        self.count as f32 * self.voxels.voxel_size().element_product()
    }

    /// Put these cells in, or take them out.
    pub fn change(&mut self, cells: &[(IVec3, bool)]) {
        let mut blocks: FastSet<IVec3> = FastSet::default();
        let mut last = None;
        for &(c, there) in cells {
            match (!self.voxels.set_voxel(c, there).is_empty(), there) {
                (false, true) => self.count += 1,
                (true, false) => self.count -= 1,
                _ => {}
            }
            let b = home(c);
            if last.replace(b) != Some(b) {
                blocks.insert(b);
            }
            // (what is next to it may be at the surface now, or covered)
            for (at, axis) in (c - b * BRICK).to_array().into_iter().zip(IVec3::AXES) {
                match at {
                    0 => _ = blocks.insert(b - axis),
                    at if at == BRICK - 1 => _ = blocks.insert(b + axis),
                    _ => {}
                }
            }
        }
        self.note(blocks);
    }

    /// See what is at the surface of these blocks.
    fn note(&mut self, blocks: FastSet<IVec3>) {
        let blocks: Vec<IVec3> = blocks.into_iter().collect();
        let now = crate::crew::survey(|| (), &blocks, |(), b| self.surface(*b));
        for (block, now) in blocks.into_iter().zip(now) {
            if now == Block::default() {
                self.blocks.remove(&block);
            } else {
                self.blocks.insert(block, now);
            }
        }
    }

    fn surface(&self, block: IVec3) -> Block {
        let mut now = Block::default();
        for c in self.voxels.voxels_in_range(block * BRICK, (block + 1) * BRICK) {
            let kind = c.state.voxel_type();
            let (word, bit) = place(c.grid_coords);
            if kind != VoxelType::Interior {
                now.surface[word] |= bit;
            }
            if matches!(kind, VoxelType::Vertex | VoxelType::Edge) {
                now.corners[word] |= bit;
            }
        }
        now
    }

    fn cell(&self, at: IVec3) -> Option<Cell> {
        Some(Cell { at, centre: self.voxels.voxel_center(at), state: self.voxels.voxel_state(at)? })
    }
}

fn home(cell: IVec3) -> IVec3 {
    cell.div_euclid(IVec3::splat(BRICK))
}

fn place(cell: IVec3) -> (usize, u64) {
    let c = cell.rem_euclid(IVec3::splat(BRICK));
    (c.z as usize, 1 << (c.x + BRICK * c.y))
}

/// All of the cells from `lo` up to but without `hi`.
fn within(lo: IVec3, hi: IVec3) -> impl Iterator<Item = IVec3> {
    (lo.z..hi.z).flat_map(move |z| (lo.y..hi.y).flat_map(move |y| (lo.x..hi.x).map(move |x| IVec3::new(x, y, z))))
}

/// The shape of a body that is made of cells.
#[derive(Clone)]
pub(super) struct Grid(pub Cells);

impl RayCast for Grid {
    fn cast_local_ray_and_get_normal(&self, ray: &Ray, max: f32, solid: bool) -> Option<RayIntersection> {
        self.0.voxels.cast_local_ray_and_get_normal(ray, max, solid)
    }
}

impl PointQuery for Grid {
    fn project_local_point(&self, p: Vec3, solid: bool) -> PointProjection {
        self.0.voxels.project_local_point(p, solid)
    }
    fn project_local_point_and_get_feature(&self, p: Vec3) -> (PointProjection, FeatureId) {
        self.0.voxels.project_local_point_and_get_feature(p)
    }
}

impl Shape for Grid {
    fn compute_local_aabb(&self) -> Aabb {
        self.0.voxels.local_aabb()
    }
    fn compute_local_bounding_sphere(&self) -> BoundingSphere {
        self.0.voxels.local_bounding_sphere()
    }
    fn clone_dyn(&self) -> Box<dyn Shape> {
        Box::new(self.clone())
    }
    fn scale_dyn(&self, _: Vec3, _: u32) -> Option<Box<dyn Shape>> {
        None
    }
    fn mass_properties(&self, density: f32) -> MassProperties {
        self.0.voxels.mass_properties(density)
    }
    fn shape_type(&self) -> ShapeType {
        ShapeType::Custom
    }
    /// Voxels to who asks what it is: the solver does not sweep those along
    /// their way, as it would a shape it does not know (which takes longer
    /// than all else in a step). They have contacts ahead of them instead.
    fn as_typed_shape(&self) -> TypedShape<'_> {
        TypedShape::Voxels(&self.0.voxels)
    }
    fn ccd_thickness(&self) -> f32 {
        self.0.voxels.ccd_thickness()
    }
    fn ccd_angular_thickness(&self) -> f32 {
        self.0.voxels.ccd_angular_thickness()
    }
}

/// The block that a cell stands for: on every side where it has a neighbour it
/// goes on to the end of the shape. The first and the last cell of it.
fn stretch(shape: &Voxels, cell: &Cell) -> [IVec3; 2] {
    let [first, end] = shape.domain();
    let (mut lo, mut hi) = (cell.at, cell.at);
    let free = cell.state.free_faces();
    for (axis, (up, down)) in
        [(AxisMask::X_POS, AxisMask::X_NEG), (AxisMask::Y_POS, AxisMask::Y_NEG), (AxisMask::Z_POS, AxisMask::Z_NEG)].into_iter().enumerate()
    {
        if !free.contains(up) {
            hi[axis] = end[axis];
        }
        if !free.contains(down) {
            lo[axis] = first[axis] - 1;
        }
    }
    [lo, hi]
}

/// That block no further than `room`: its centre and half its size.
fn block(shape: &Voxels, [lo, hi]: [IVec3; 2], cell: &Cell, room: &Aabb) -> (Vec3, Cuboid) {
    let (mut a, mut b) = (shape.voxel_center(lo), shape.voxel_center(hi));
    for k in 0..3 {
        if lo[k] != cell.at[k] {
            a[k] = a[k].max(room.mins[k]);
        }
        if hi[k] != cell.at[k] {
            b[k] = b[k].min(room.maxs[k]);
        }
    }
    (a.midpoint(b), Cuboid::new((b - a) / 2.0 + shape.voxel_size() / 2.0))
}

/// The contacts between the cells `a` and the cells `b`, which `t` takes into
/// the frame of `a`, no further apart than `d`: one manifold for each two
/// blocks that touch.
pub(super) fn contacts(t: &Pose, of: &Cells, with: &Cells, d: f32, manifolds: &mut Vec<ContactManifold>) {
    let (a, b) = (&of.voxels, &with.voxels);
    let back = t.inverse();
    let half = [a.voxel_size() / 2.0, b.voxel_size() / 2.0];
    let bounds = [a.local_aabb().loosened(d / 2.0), b.local_aabb().loosened(d / 2.0)];
    let Some((in_a, in_b)) = bounds[0].aligned_intersections(t, &bounds[1]) else { return };
    // how far the blocks go on, in either frame
    let margin = (half[0] + half[1]) * 10.0;
    let reach = |other: Aabb, own: &Aabb| {
        let other = other.add_half_extents(margin);
        other.intersection(&own.add_half_extents(margin)).unwrap_or(other)
    };
    let room = [reach(b.compute_aabb(t), &bounds[0]), reach(a.compute_aabb(&back), &bounds[1])];

    let deep = DEEP * a.voxel_size().x;
    // (one table for all pairs: to grow one for each took longer than to look)
    let mut found = FOUND.take();
    found.clear();
    let mut kept: Vec<u32> = vec![];
    let mut meet = |x: &Cell, y: &Cell| {
        use VoxelType::{Edge, Face, Vertex};
        if !matches!((x.state.voxel_type(), y.state.voxel_type()), (Vertex, Vertex | Edge | Face) | (Edge | Face, Vertex) | (Edge, Edge)) {
            return;
        }
        let (sx, sy) = (stretch(a, x), stretch(b, y));
        let k = *found.entry([sx[0], sx[1], sy[0], sy[1]]).or_insert_with(|| {
            // (which cells they were is told by where the points are)
            let mut m = ContactManifold::with_data(0, 0, ContactManifoldData::default());
            let ((at, one), (to, other)) = (block(a, sx, x, &room[0]), block(b, sy, y, &room[1]));
            m.set_subshape_pos1(Some(Pose::from_translation(at)));
            m.set_subshape_pos2(Some(Pose::from_translation(to)));
            let t = Pose::from_translation(-at) * t * Pose::from_translation(to);
            // (two boxes are always supported)
            let _ = PersistentQueryDispatcher::<ContactManifoldData, ContactData>::contact_manifold_convex_convex(
                &DefaultQueryDispatcher,
                &t,
                &one,
                &other,
                None,
                None,
                d,
                &mut m,
            );
            manifolds.push(m);
            kept.push(0);
            manifolds.len() - 1
        });
        // of the points of the blocks those count that are on these cells
        let m = &manifolds[k];
        let own = [Cuboid::new(half[0] + 1e-2), Cuboid::new(half[1] + 1e-2)];
        let at = [m.subshape_pos1(), m.subshape_pos2()].map(|p| p.map_or(Vec3::ZERO, |p| p.translation));
        for (i, p) in m.points.iter().enumerate() {
            if p.dist < 0.0 {
                // is the way out through here, or through the inside of what
                // the block was stretched to?
                let from = Cuboid::new(half[0]).local_support_point(-m.local_n1) + x.centre;
                let to = Cuboid::new(half[1]).support_point(&(t * Pose::from_translation(y.centre)), m.local_n1);
                if (to - from).dot(-m.local_n1) >= p.dist {
                    continue;
                }
            }
            let (one, two) = (at[0] + p.local_p1, at[1] + p.local_p2);
            let on = own[0].contains_local_point(one - x.centre) && own[1].contains_local_point(two - y.centre);
            let on = on && (p.dist > -deep || both_are(one.midpoint(t * two), m.local_n1, -p.dist, of, with, &back));
            kept[k] |= u32::from(on) << i;
        }
    };
    round_corners(of, with, &in_a, &back, half[0] + d, &mut |x, y| meet(x, y));
    round_corners(with, of, &in_b, t, half[1] + d, &mut |y, x| meet(x, y));

    for (m, kept) in manifolds.iter_mut().zip(kept) {
        let mut k = 0;
        m.points.retain(|_| {
            k += 1;
            kept >> (k - 1) & 1 != 0
        });
    }
    if found.capacity() <= 1 << 12 {
        FOUND.set(found);
    }
}

thread_local! {
    static FOUND: std::cell::Cell<FastMap<[IVec3; 4], usize>> = Default::default();
}

/// Contacts that are no deeper than this, to the size of a cell, are not
/// looked at any further.
const DEEP: f32 = 0.1;

/// Is there anything of both shapes round `p`, the middle of a contact that
/// is so `deep` along `n`, as far to the side of it (within a cell)? If there
/// is not, they meet side by side there, and it is shorter to go that way.
/// `back` takes what is in the frame of `a` into that of `b`.
fn both_are(p: Vec3, n: Vec3, deep: f32, a: &Cells, b: &Cells, back: &Pose) -> bool {
    // (eight ways round, none of them along the faces of a cell)
    const NEAR: f32 = 0.382_683_43;
    const FAR: f32 = 0.923_879_5;
    let (u, v) = n.any_orthonormal_pair();
    let far = deep.min(0.9 * a.voxels.voxel_size().x);
    let cell = |s: &Cells, p: Vec3| s.has((p / s.voxels.voxel_size()).floor().as_ivec3());
    let ways = [(NEAR, FAR), (FAR, NEAR), (NEAR, -FAR), (FAR, -NEAR), (-NEAR, FAR), (-FAR, NEAR), (-NEAR, -FAR), (-FAR, -NEAR)];
    ways.into_iter().map(|(x, y)| p + (u * x + v * y) * far).any(|q| cell(a, q) && cell(b, back * q))
}

/// Every edge and corner of `from` in the box `room` with every cell at the
/// surface of `to` that a box of `half` round it reaches into. `t` takes the
/// one into the frame of the other.
fn round_corners(from: &Cells, to: &Cells, room: &Aabb, t: &Pose, half: Vec3, meet: &mut dyn FnMut(&Cell, &Cell)) {
    let [lo, hi] = from.voxels.voxel_range_intersecting_local_aabb(room);
    let size = from.voxels.voxel_size();
    let turned = Cuboid::new(Vec3::splat(BRICK as f32 / 2.0) * size - size / 2.0 + half);
    let one = Cuboid::new(half);
    let mut near: Vec<(IVec3, &Block)> = vec![];
    for b in within(home(lo), home(hi - 1) + 1) {
        let Some(own) = from.blocks.get(&b).filter(|own| own.corners.iter().any(|w| *w != 0)) else { continue };
        // the blocks that any cell of this one could touch
        let middle = (b.as_vec3() + 0.5) * BRICK as f32 * size;
        let [first, end] = to.voxels.voxel_range_intersecting_local_aabb(&turned.compute_aabb(&(t * Pose::from_translation(middle))));
        near.clear();
        near.extend(within(home(first), home(end - 1) + 1).filter_map(|k| Some((k, to.blocks.get(&k)?))));
        if near.is_empty() {
            continue;
        }
        for (z, &word) in own.corners.iter().enumerate() {
            let mut left = word;
            while left != 0 {
                let k = left.trailing_zeros() as i32;
                left &= left - 1;
                let at = b * BRICK + IVec3::new(k % BRICK, k / BRICK, z as i32);
                if at.cmplt(lo).any() || at.cmpge(hi).any() {
                    continue;
                }
                let centre = from.voxels.voxel_center(at);
                let [first, end] = to.voxels.voxel_range_intersecting_local_aabb(&one.compute_aabb(&(t * Pose::from_translation(centre))));
                let mut own: Option<Cell> = None;
                for (block, cells) in &near {
                    let low = *block * BRICK;
                    for q in within(first.max(low), end.min(low + BRICK)) {
                        let (word, bit) = place(q);
                        if cells.surface[word] & bit != 0 {
                            let Some(x) = own.or_else(|| from.cell(at)) else { continue };
                            own = Some(x);
                            to.cell(q).iter().for_each(|y| meet(&x, y));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{hash2, unit};

    /// A house of thin walls with doors, a slab with steps, a ragged lump.
    fn shape(kind: u32, seed: u32) -> Cells {
        let mut cells = vec![];
        let size = [IVec3::new(18, 25, 14), IVec3::new(40, 6, 40), IVec3::splat(7)][kind as usize];
        for i in 0..size.element_product() {
            let c = IVec3::new(i % size.x, i / size.x % size.y, i / (size.x * size.y));
            let roll = unit(hash2(seed, i, kind as i32));
            let there = match kind {
                0 => (c.x < 2 || c.z < 2 || c.x >= size.x - 2 || c.z >= size.z - 2 || c.y % 12 == 0) && !(c.x / 4 == 2 && c.y % 12 > 3),
                1 => c.y < 2 + (c.x / 9 + c.z / 13) % 4,
                _ => roll < 0.7,
            };
            if there {
                cells.push(c - size / 2);
            }
        }
        Cells::new(0.1, &cells)
    }

    /// What two parts of a thing are to one another that a crack with teeth
    /// has gone through: they touch all along it, and neither is in the other.
    /// They stay where they are, also when they have moved a little.
    #[test]
    fn what_fits_together_is_not_driven_apart() {
        let size = IVec3::new(24, 12, 9);
        let all = || (0..size.element_product()).map(move |i| IVec3::new(i % size.x, i / size.x % size.y, i / (size.x * size.y)));
        for seed in 0..12 {
            let above = |c: &IVec3| c.y >= 5 + (unit(hash2(seed, c.x / 2, c.z / 2)) * 3.0) as i32;
            let (upper, lower): (Vec<IVec3>, Vec<IVec3>) = all().partition(above);
            let (upper, lower) = (Cells::new(0.1, &upper), Cells::new(0.1, &lower));
            for k in 0..8 {
                let roll = |i: i32| unit(hash2(seed + 99, k, i)) * 2.0 - 1.0;
                let (far, turned) = (0.002 * k as f32, 0.001 * k as f32);
                let turn = glam::Quat::from_scaled_axis(Vec3::new(roll(0), roll(1), roll(2)) * turned);
                let t = Pose::from_parts(Vec3::new(roll(3), roll(4), roll(5)) * far, turn);
                let mut found = vec![];
                contacts(&t, &lower, &upper, 0.004, &mut found);
                let points: Vec<f32> = found.iter().flat_map(|m| m.points.iter().map(|p| p.dist)).collect();
                assert!(points.len() > 20, "{} points", points.len());
                // (as deep as the two are moved and turned into one another)
                let most = far * 1.8 + turned * 5.0 + 0.011;
                let deepest = points.iter().copied().fold(0.0, f32::min);
                assert!(deepest > -most, "{deepest} m deep, moved by {far} m at most");
            }
        }
    }

    /// And so the upper part of a wall stays on the lower one, however long it
    /// stands there.
    #[test]
    fn a_wall_stands_on_its_crack() {
        use crate::{body::VoxelBody, material::ids::BRICK, scene::dm, sim::Sim, world::World, RES, VOXEL_M};
        for seed in 0..4 {
            let mut w = World::with_chunks(dm(2, 2, 2));
            w.fill_box(IVec3::ZERO, dm(64, 4, 64), crate::material::ids::STONE);
            let mut s = Sim::new(w);
            let size = dm(20, 16, 3);
            let all = (0..size.element_product()).map(|i| IVec3::new(i % size.x, i / size.x % size.y, i / (size.x * size.y)));
            let above = |c: &IVec3| c.y / RES >= 6 + (unit(hash2(seed, c.x / RES / 2, c.z / RES)) * 4.0) as i32;
            let (upper, lower): (Vec<IVec3>, Vec<IVec3>) = all.partition(above);
            let [_, upper] = [lower, upper].map(|cells| {
                let cells: Vec<_> = cells.into_iter().map(|c| (c + dm(20, 4, 30), BRICK)).collect();
                s.spawn_body(VoxelBody::from_world_cells(0, &cells))
            });
            let at = |s: &Sim| s.bodies.iter().find(|b| b.id == upper).expect("it is there").com_world();
            let from = at(&s);
            let mut far = 0.0f32;
            for _ in 0..180 {
                s.step();
                far = far.max(at(&s).distance(from) * VOXEL_M);
            }
            assert!(far < 0.01, "wall {seed}: its upper part went {far} m");
        }
    }

    /// What is found is what the stock dispatcher finds, wherever the two are,
    /// but for what is in the block of a cell and in no cell.
    #[test]
    fn the_contacts_are_those_of_the_stock_dispatcher() {
        let points = |manifolds: &[ContactManifold], counts: &dyn Fn(&ContactManifold, Vec3, Vec3, f32) -> bool| {
            let mut all: Vec<[i64; 7]> = vec![];
            for m in manifolds {
                let at = m.subshape_pos1().map_or(Vec3::ZERO, |p| p.translation);
                let to = m.subshape_pos2().map_or(Vec3::ZERO, |p| p.translation);
                let n = m.local_n1;
                let own = m.points.iter().filter(|p| counts(m, at + p.local_p1, to + p.local_p2, p.dist));
                all.extend(own.map(|p| {
                    let q = at + p.local_p1;
                    [q.x, q.y, q.z, n.x, n.y, n.z, p.dist].map(|v| (f64::from(v) * 1e4).round() as i64)
                }));
            }
            all.sort_unstable();
            all
        };
        let (mut touching, mut most, mut wrong) = (0, 0, 0);
        for i in 0..240u32 {
            let roll = |k: i32| unit(hash2(0x7E57, i as i32, k)) * 2.0 - 1.0;
            let (a, b) = (shape(i % 3, i), shape(i / 3 % 3, i + 1));
            let turn = glam::Quat::from_scaled_axis(Vec3::new(roll(0), roll(1), roll(2)) * if i % 4 == 0 { 0.0 } else { 3.0 });
            let apart = (a.voxels.local_aabb().half_extents() + b.voxels.local_aabb().half_extents()).min_element();
            let t = Pose::from_parts(Vec3::new(roll(3), roll(4), roll(5)).normalize() * apart * (0.7 + 0.4 * roll(6)), turn);
            let d = if i % 5 == 0 { 0.3 } else { 0.004 };
            let (mut ours, mut stock) = (vec![], vec![]);
            contacts(&t, &a, &b, d, &mut ours);
            PersistentQueryDispatcher::<ContactManifoldData, ContactData>::contact_manifolds(
                &DefaultQueryDispatcher,
                &t,
                &a.voxels,
                &b.voxels,
                d,
                &mut stock,
                &mut None,
            )
            .unwrap();
            let back = t.inverse();
            let shared = |m: &ContactManifold, p: Vec3, q: Vec3, dist: f32| dist > -DEEP * 0.1 || both_are(p.midpoint(t * q), m.local_n1, -dist, &a, &b, &back);
            let every = points(&stock, &|_, _, _, _| true).len();
            let (ours, stock) = (points(&ours, &|_, _, _, _| true), points(&stock, &shared));
            assert_eq!(ours, stock, "the pair {i}");
            wrong += every - stock.len();
            touching += usize::from(!ours.is_empty());
            most = most.max(ours.len());
        }
        assert!(touching > 100 && most > 40 && wrong > 0, "{touching} touch, at most at {most} points, {wrong} were wrong");
    }

    /// What is at the surface is known as well after a change as if the shape
    /// had been made anew.
    #[test]
    fn a_changed_shape_knows_its_surface() {
        let mut now = shape(0, 1);
        let mut there: std::collections::BTreeSet<[i32; 3]> = now.voxels.voxels().map(|c| c.grid_coords.to_array()).collect();
        for step in 0..40 {
            let roll = |k: i32| unit(hash2(0xCE11, step, k));
            let at = (Vec3::new(roll(0), roll(1), roll(2)) * Vec3::new(20.0, 28.0, 16.0)).as_ivec3() - IVec3::new(10, 14, 8);
            let put = roll(3) < 0.4;
            let cells: Vec<_> = within(at, at + 3).map(|c| (c, put)).collect();
            now.change(&cells);
            for (c, _) in cells {
                if put {
                    there.insert(c.to_array())
                } else {
                    there.remove(&c.to_array())
                };
            }
            let anew = Cells::new(0.1, &there.iter().map(|c| IVec3::from(*c)).collect::<Vec<_>>());
            assert!(now.blocks == anew.blocks, "after {step} changes");
            assert_eq!(now.count, there.len());
        }
    }

    /// The solver leaves out of its sweeps what it takes for voxels.
    #[test]
    fn a_grid_is_not_swept() {
        let grid = Grid(shape(0, 1));
        assert!(matches!(grid.as_typed_shape(), TypedShape::Voxels(_)));
        let mut pw = rapier3d::prelude::PhysicsWorld::new();
        super::super::manifolds::configure(&mut pw, Default::default());
        let body = pw.insert_body(rapier3d::prelude::RigidBodyBuilder::dynamic().linvel(Vec3::NEG_Y * 60.0).build());
        let shape = rapier3d::prelude::SharedShape(std::sync::Arc::new(grid));
        pw.insert_collider(rapier3d::prelude::ColliderBuilder::new(shape).build(), Some(body));
        pw.step();
        assert!(!pw.bodies[body].is_ccd_active());
    }
}
