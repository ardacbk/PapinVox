//! The land as the solver sees it: the exposed 10 cm cells around the bodies.
//!
//! To the solver a collider is one thing. When one changes it wakes all that
//! is near its bounds, and the land's are around everything: a pebble that
//! rolled into a new block, or a stroke of the spade, woke every pile and
//! hanging chain there was. So the land's collider never changes. It looks
//! its contacts up in cells kept here, and [`Land::refresh`] tells where
//! those became others, for the bodies there and no one else.
//!
//! What a block holds follows from the world alone, whatever has been
//! mirrored next to it and when.

use super::cells::Cells;
use super::{join, stops_half, Span, BLOCK, PCELL_M};
use crate::fasthash::FastMap;
use crate::world::{Brick, World, BRICK, CHUNK};
use crate::RES;
use glam::{IVec3, Vec3};
use rapier3d::parry::bounding_volume::{Aabb, BoundingSphere};
use rapier3d::parry::mass_properties::MassProperties;
use rapier3d::parry::query::{PointProjection, PointQuery, Ray, RayCast, RayIntersection};
use rapier3d::parry::shape::{FeatureId, Shape, ShapeType, SharedShape, TypedShape};
use std::collections::BTreeSet;
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard};

/// The land has no edge, but the solver sorts what it holds by bounds: these
/// (m, either way) are further than its coordinates are any good.
const EVERYWHERE_M: f32 = 65536.0;

/// The exposed cells of a block: a bit each, x first, a word for each z.
type Skin = [u64; BRICK as usize];

/// The collider's shape.
#[derive(Clone)]
pub(super) struct Ground(Arc<RwLock<Cells>>);

impl Ground {
    pub fn cells(&self) -> RwLockReadGuard<'_, Cells> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }
}

impl RayCast for Ground {
    fn cast_local_ray_and_get_normal(&self, ray: &Ray, max: f32, solid: bool) -> Option<RayIntersection> {
        self.cells().voxels().cast_local_ray_and_get_normal(ray, max, solid)
    }
}

impl PointQuery for Ground {
    fn project_local_point(&self, p: Vec3, solid: bool) -> PointProjection {
        self.cells().voxels().project_local_point(p, solid)
    }
    fn project_local_point_and_get_feature(&self, p: Vec3) -> (PointProjection, FeatureId) {
        self.cells().voxels().project_local_point_and_get_feature(p)
    }
}

impl Shape for Ground {
    fn compute_local_aabb(&self) -> Aabb {
        Aabb::new(Vec3::splat(-EVERYWHERE_M), Vec3::splat(EVERYWHERE_M))
    }
    fn compute_local_bounding_sphere(&self) -> BoundingSphere {
        self.compute_local_aabb().bounding_sphere()
    }
    fn clone_dyn(&self) -> Box<dyn Shape> {
        Box::new(self.clone())
    }
    fn scale_dyn(&self, _: Vec3, _: u32) -> Option<Box<dyn Shape>> {
        None
    }
    fn mass_properties(&self, _: f32) -> MassProperties {
        MassProperties::default()
    }
    fn shape_type(&self) -> ShapeType {
        ShapeType::Custom
    }
    fn as_typed_shape(&self) -> TypedShape<'_> {
        TypedShape::Custom(self)
    }
    fn ccd_thickness(&self) -> f32 {
        PCELL_M
    }
    fn ccd_angular_thickness(&self) -> f32 {
        std::f32::consts::FRAC_PI_2
    }
}

pub(super) struct Land {
    ground: Ground,
    blocks: FastMap<(i32, i32, i32), Skin>,
    /// Blocks to look at (again).
    due: BTreeSet<(i32, i32, i32)>,
    /// What was edited in each block since the last refresh.
    news: FastMap<(i32, i32, i32), Span>,
    /// The exposed cells mirrored.
    pub count: usize,
}

impl Land {
    pub fn new() -> Self {
        let none = Cells::new(PCELL_M, &[]);
        Self { ground: Ground(Arc::new(RwLock::new(none))), blocks: FastMap::default(), due: BTreeSet::new(), news: FastMap::default(), count: 0 }
    }

    pub fn shape(&self) -> SharedShape {
        SharedShape(Arc::new(self.ground.clone()))
    }

    /// Mirror block `b` too.
    pub fn need(&mut self, b: IVec3) {
        if !self.blocks.contains_key(&super::key(b)) {
            self.due.insert(super::key(b));
        }
    }

    /// Something was edited between the cells `lo` and `hi`, all in one
    /// block.
    pub fn edited(&mut self, lo: IVec3, hi: IVec3) {
        let b = super::key(lo.div_euclid(IVec3::splat(BLOCK)));
        self.news.entry(b).and_modify(|at| *at = join(*at, (lo, hi))).or_insert((lo, hi));
        if !self.blocks.is_empty() {
            self.moved(lo, hi);
        }
    }

    /// What was edited of late that the skin of block `b` depends on.
    fn news_round(news: &FastMap<(i32, i32, i32), Span>, b: (i32, i32, i32)) -> Option<Span> {
        let beside = (-1..=1).flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| (b.0 + x, b.1 + y, b.2 + z))));
        beside.filter_map(|n| news.get(&n).copied()).filter(|&(lo, hi)| around(lo, hi).any(|a| a == b)).reduce(join)
    }

    /// The land from cell `lo` to cell `hi` came or went.
    pub fn moved(&mut self, lo: IVec3, hi: IVec3) {
        self.due.extend(around(lo, hi).filter(|b| self.blocks.contains_key(b)));
    }

    /// Bring the mirror up to date with `world`. Returns where it is no longer
    /// what a body there knew, in cells of the world, both ends in it. (A
    /// block mirrored for the first time tells nothing new by itself.)
    pub fn refresh(&mut self, world: &World) -> Vec<Span> {
        let news = std::mem::take(&mut self.news);
        if self.due.is_empty() {
            return vec![];
        }
        let due: Vec<_> = std::mem::take(&mut self.due).into_iter().collect();
        let skins = crate::crew::survey(|| (), &due, |(), &(x, y, z)| skin(world, IVec3::new(x, y, z)));
        let mut cells = self.ground.0.write().unwrap_or_else(PoisonError::into_inner);
        let (mut out, mut changes) = (vec![], vec![]);
        for (block, skin) in due.into_iter().zip(skins) {
            let was = self.blocks.insert(block, skin);
            let mut at: Option<Span> = None;
            for (z, (&now, old)) in skin.iter().zip(was.unwrap_or_default()).enumerate() {
                let mut other = now ^ old;
                while other != 0 {
                    let k = other.trailing_zeros() as i32;
                    other &= other - 1;
                    let q = IVec3::from(block) * BRICK + IVec3::new(k % BRICK, k / BRICK, z as i32);
                    let bare = now >> k & 1 != 0;
                    changes.push((q, bare));
                    self.count = if bare { self.count + 1 } else { self.count - 1 };
                    at = Some(at.map_or((q, q), |a| join(a, (q, q))));
                }
            }
            out.extend(match was {
                Some(_) => at.map(|(lo, hi)| (lo * RES, (hi + 1) * RES - 1)),
                None => Self::news_round(&news, block),
            });
        }
        cells.change(&changes);
        out
    }

    pub fn holds(&self, block: IVec3) -> bool {
        self.blocks.contains_key(&super::key(block))
    }

    /// Is there anything in cell `q` (10 cm) for a body to touch?
    pub fn has(&self, q: IVec3) -> bool {
        self.ground.cells().has(q)
    }

    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Is the mirror what `world` makes of it now?
    pub fn is_true_to(&self, world: &World) -> bool {
        self.blocks.iter().all(|(&b, is)| {
            let b = IVec3::from(b);
            let mirrored = |k: i32| self.has(b * BRICK + IVec3::new(k % BRICK, k / BRICK % BRICK, k / (BRICK * BRICK)));
            *is == skin(world, b) && (0..BRICK.pow(3)).all(|k| mirrored(k) == (is[(k >> 6) as usize] >> (k & 63) & 1 != 0))
        })
    }
}

/// The blocks whose skin depends on the cells from `lo` to `hi`. (What is next
/// to them may be exposed now, or covered.)
fn around(lo: IVec3, hi: IVec3) -> impl Iterator<Item = (i32, i32, i32)> {
    let (lo, hi) = ((lo - RES).div_euclid(IVec3::splat(BLOCK)), (hi + RES).div_euclid(IVec3::splat(BLOCK)));
    (lo.z..=hi.z).flat_map(move |z| (lo.y..=hi.y).flat_map(move |y| (lo.x..=hi.x).map(move |x| (x, y, z))))
}

/// The solid cells of block `b` with a face in the open. Land that is not
/// loaded counts as solid.
fn skin(world: &World, b: IVec3) -> Skin {
    // the solid ones, and those around the block: a row along x is a word
    const N: i32 = BRICK + 2;
    const SIDE: i32 = CHUNK / BRICK;
    let base = b * BRICK - IVec3::ONE;
    let hi = base + IVec3::splat(N);
    let mut rows = [0u16; (N * N) as usize];
    let (first, last) = (base.div_euclid(IVec3::splat(SIDE)), (hi - IVec3::ONE).div_euclid(IVec3::splat(SIDE)));
    for cz in first.z..=last.z {
        for cy in first.y..=last.y {
            for cx in first.x..=last.x {
                let coord = IVec3::new(cx, cy, cz);
                let chunk = world.chunk(coord);
                let uniform = match chunk {
                    None => Some(true),
                    Some(c) if c.is_collapsed() => Some(stops_half(c.brick(0))),
                    _ => None,
                };
                if uniform == Some(false) {
                    continue;
                }
                let origin = coord * SIDE;
                let (lo, end) = (base.max(origin), hi.min(origin + IVec3::splat(SIDE)));
                for z in lo.z..end.z {
                    for y in lo.y..end.y {
                        for x in lo.x..end.x {
                            let (d, l) = (IVec3::new(x, y, z) - base, IVec3::new(x, y, z) - origin);
                            let solid = || match chunk.unwrap().brick((l.x + SIDE * (l.y + SIDE * l.z)) as usize) {
                                Brick::Empty => false,
                                b => stops_half(b),
                            };
                            rows[(d.y + N * d.z) as usize] |= u16::from(uniform.unwrap_or_else(solid)) << d.x;
                        }
                    }
                }
            }
        }
    }
    let mut out = Skin::default();
    for z in 1..=BRICK {
        for y in 1..=BRICK {
            let row = |dy: i32, dz: i32| rows[(y + dy + N * (z + dz)) as usize];
            let s = row(0, 0);
            let covered = s << 1 & s >> 1 & row(1, 0) & row(-1, 0) & row(0, 1) & row(0, -1);
            let bare = u64::from((s & !covered) >> 1 & 0xff);
            out[(z - 1) as usize] |= bare << ((y - 1) * BRICK);
        }
    }
    out
}
