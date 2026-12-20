//! Vertical finite-volume transport and two-way coupling at moving faces.
//! Velocities use mm/s. A 20 cm layer at 30 Hz has a one-cell Courant
//! limit of 6000 mm/s. Simultaneously leaving volume frees capacity in the
//! same solve, so a continuous pour cannot break into alternating gaps.
use super::*;
use crate::{
    body::VoxelBody,
    fasthash::{FastMap, FastSet},
};

const LIMIT: i32 = super::MAX_FALL_SPEED as i32;
const GRAVITY: i32 = 327; // 9.81 m/s² at 30 Hz

#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Impact {
    impulse: Vec3,
    angular: Vec3,
    relative_work: f32,
}
impl Impact {
    /// A mass in kilograms stopped along a surface normal. Only the
    /// approaching component, measured at the actual contact point, acts.
    pub(super) fn collide(&mut self, body: &VoxelBody, at: Vec3, normal: Vec3, velocity: Vec3, mass: f32) -> bool {
        let arm = (at - body.com_world()) * crate::voxel_size_m();
        let approach = (body.motion().at(at) - velocity).dot(normal);
        if approach <= 0.0 {
            return false;
        }
        let impulse = -normal * (mass * approach);
        self.impulse += impulse;
        self.angular += arm.cross(impulse);
        self.relative_work += mass * approach * approach;
        true
    }

    pub(crate) fn load(&self, b: &VoxelBody) -> (Vec3, Vec3) {
        // Limit a light free surface by its effective response at all hit
        // points together. Independent per-voxel caps can reverse the flow.
        let local = b.rot.inverse() * self.angular;
        let response = self.impulse.length_squared() / b.mass.mass_kg + local.dot(b.mass.inertia.inverse() * local);
        let factor = self.relative_work / (self.relative_work + response).max(1.0e-12);
        let hz = crate::sim::TICK_HZ as f32;
        (self.impulse * (factor * hz), self.angular * (factor * hz))
    }
}

/// A vertical sheet occupies the middle of a column first. Adjacent wet
/// columns share the wide axis. This ordering drives both contact probes
/// and the visible water cubes.
#[derive(Clone, Copy)]
struct Section {
    edge: i32,
    along_x: bool,
    cubes: i32,
}
impl Section {
    fn new(v: u16, along_x: bool) -> Self {
        let edge = 2 * crate::res();
        let cubes = (i32::from(v) * edge.pow(3) + i32::from(FULL) / 2) / i32::from(FULL);
        Self { edge, along_x, cubes }
    }
    fn rank(self, x: i32, z: i32) -> i32 {
        let centre = |x: i32| if x >= self.edge / 2 { 2 * x - self.edge } else { self.edge - 1 - 2 * x };
        let (major, minor) = if self.along_x { (z, x) } else { (x, z) };
        centre(major) * self.edge + centre(minor)
    }
    fn height(self, x: i32, z: i32) -> i32 {
        (self.cubes - self.rank(x, z) * self.edge).clamp(0, self.edge)
    }
}

struct Target<'a> {
    body: &'a VoxelBody,
    lo: IVec3,
    hi: IVec3,
}

impl Water {
    pub(crate) fn set_coupled(&mut self, enabled: bool) {
        if enabled == self.coupled {
            return;
        }
        self.coupled = enabled;
        for c in self.chunks.values_mut() {
            c.geo.fill(UNKNOWN);
            c.shown.fill(UNKNOWN);
        }
        // Earlier rules did not write falling water to the solid grid.
        // Rebuild every active fall, even one with zero net volume change.
        self.render_dirty.extend(self.active.iter().copied());
        self.render_dirty.extend(self.flow.keys().map(|&w| key(w)));
        self.down.clear();
        self.passages.clear();
    }

    // Horizontal flux crosses free space at the surface. In a wet column
    // the pressure wave carries the entire connected depth along with it.
    // Redistribute the measured horizontal momentum by mass, including
    // the residue. Never mix across a floor or into a free jet.
    pub(super) fn column_current(&mut self, world: &World) {
        let mut visited = FastSet::default();
        let seeds: Vec<_> = self.flow.iter().filter_map(|(&p, v)| (v.x != 0 || v.z != 0).then_some(p)).collect();
        for seed in seeds {
            if self.vol(seed) == 0 || visited.contains(&seed) || self.down.contains_key(&seed) {
                continue;
            }
            let mut lo = seed;
            let mut hi = seed;
            let connected = |water: &mut Self, w: IVec3| {
                let up = w + IVec3::Y;
                water.vol(w) > 0
                    && water.vol(up) > 0
                    && water.vol(w) >= water.cap(world, w)
                    && !water.down.contains_key(&w)
                    && !water.down.contains_key(&up)
                    && water.face(world, w, IVec3::Y) > 0
            };
            while connected(self, lo - IVec3::Y) {
                lo -= IVec3::Y;
            }
            while connected(self, hi) {
                hi += IVec3::Y;
            }
            if lo == hi {
                continue;
            }
            let mut momentum = IVec3::ZERO;
            let mut mass = 0i64;
            for y in lo.y..=hi.y {
                let p = lo.with_y(y);
                visited.insert(p);
                mass += i64::from(self.vol(p));
                if let Some(f) = self.flow.get(&p) {
                    momentum += *f;
                }
            }
            let mut assigned = IVec3::ZERO;
            let mut volume = 0i64;
            for y in lo.y..=hi.y {
                let p = lo.with_y(y);
                volume += i64::from(self.vol(p));
                let share = (momentum.as_i64vec3() * volume / mass).as_ivec3();
                let f = self.flow.entry(p).or_default();
                f.x = share.x - assigned.x;
                f.z = share.z - assigned.z;
                assigned = share;
            }
        }
    }

    fn along_x(&self, w: IVec3) -> bool {
        let n = |d| i32::from(self.down.contains_key(&(w + d))) + i32::from(self.down.contains_key(&(w - d)));
        n(IVec3::X) > n(IVec3::Z)
    }

    pub(crate) fn in_fall(&self, p: Vec3) -> bool {
        self.down.contains_key(&wcell(p.floor().as_ivec3()))
    }

    pub(super) fn falling_writes(&mut self, world: &World, w: IVec3, writes: &mut Vec<(IVec3, MaterialId)>) -> bool {
        if !self.down.contains_key(&w) {
            return false;
        }
        let v = self.vol(w);
        let along_x = self.along_x(w);
        let code = 0x8000 | (u16::from(along_x) << 10) | v;
        let (c, i) = Self::chunk_of(w);
        let ch = self.chunks.entry(c).or_insert_with(WChunk::new);
        if ch.shown[i] == code {
            return true;
        }
        ch.shown[i] = code;
        let shape = Section::new(v, along_x);
        let n = shape.edge;
        for z in 0..n {
            for x in 0..n {
                let height = shape.height(x, z);
                for y in 0..n {
                    let p = w * n + IVec3::new(x, y, z);
                    let m = world.material(p);
                    if m != AIR && m != WATER {
                        continue;
                    }
                    let target = if y >= n - height && self.passages.get(&w).is_none_or(|c| c.contains(p)) { WATER } else { AIR };
                    if m != target {
                        writes.push((p, target));
                    }
                }
            }
        }
        true
    }

    /// One ray through each occupied voxel column, at the actual body
    /// pose. Only the nearest surface can take that column's momentum.
    fn intercept(&mut self, w: IVec3, v: u16, units: u16, velocity: i32, objects: &[Target<'_>]) -> u16 {
        let mut candidates = objects.iter().filter(|o| w.cmpge(o.lo).all() && w.cmple(o.hi).all()).peekable();
        if candidates.peek().is_none() {
            return 0;
        }
        let shape = Section::new(v, self.along_x(w));
        let n = shape.edge;
        let mut covered = 0;
        let speed = velocity as f32 * 0.001;
        let dv = Vec3::NEG_Y * n as f32;
        for z in 0..n {
            for x in 0..n {
                let depth = shape.height(x, z);
                if depth == 0 {
                    continue;
                }
                let start = (w * n + IVec3::new(x, n, z)).as_vec3() + Vec3::new(0.5, 0., 0.5);
                let mut nearest = 1.;
                let mut contact = None;
                for obj in candidates.clone() {
                    if let Some(hit) = obj.body.raycast(start, dv, nearest) {
                        nearest = hit.t;
                        contact = Some((obj.body, hit.normal));
                    }
                }
                let Some((body, normal)) = contact else {
                    continue;
                };
                let at = start + dv * nearest;
                let mass = f32::from(units) / f32::from(UNIT) * depth as f32 / shape.cubes as f32;
                if self.impacts.entry(body.id).or_default().collide(body, at, normal, Vec3::NEG_Y * speed, mass) {
                    covered += depth;
                }
            }
        }
        if covered == 0 {
            return 0;
        }
        ((i32::from(units) * covered + shape.cubes / 2) / shape.cubes) as u16
    }

    /// The active set is ordered by x, y, z. Each column is therefore
    /// visited bottom up even at negative coordinates. Only the outflow
    /// budget is forwarded to the next cell. A parcel moves at most once.
    pub(super) fn fall(&mut self, world: &World, act: &[IVec3], bodies: &[VoxelBody], changed: &mut Vec<u64>) -> u64 {
        let objects: Vec<_> = bodies
            .iter()
            .map(|b| {
                let (lo, hi) = b.world_aabb();
                Target { body: b, lo: wcell(lo.floor().as_ivec3()), hi: wcell(hi.floor().as_ivec3()) }
            })
            .collect();
        let mut out = FastMap::default();
        let mut momentum: FastMap<IVec3, i32> = FastMap::default();
        let mut stopped = FastSet::default();
        let mut flux = Vec::new();
        for &w in act {
            let below = w - IVec3::Y;
            let v = self.vol(w);
            let k = self.face(world, w, IVec3::NEG_Y);
            if k == 0 {
                continue;
            }
            let gap = self.cap(world, below).saturating_sub(self.vol(below));
            let available = gap + out.get(&below).copied().unwrap_or(0u16);
            if available == 0 {
                continue;
            }
            let old = self.down.get(&w).copied().unwrap_or(0);
            let speed = if old == 0 {
                // The centre of a layer falls half a cell to its lower face.
                // sqrt(2 g h) in mm/s, before the first face crossing.
                1401
            } else {
                (i32::from(old) + GRAVITY).min(LIMIT)
            };
            let travel = (i32::from(v) * speed + LIMIT / 2) / LIMIT;
            let supported = old == 0 && self.vol(below) > 0 && !self.down.contains_key(&below);
            let want = if supported { i32::from(v) } else { travel.max(1) };
            let f = want.min(i32::from(available)).min(i32::from(k) * i32::from(UNIT) * 2) as u16;
            if f == 0 {
                continue;
            }
            // Only a free jet carries ballistic momentum. A submerged
            // obstacle already receives the current and buoyancy force.
            let blocked = if supported { 0 } else { self.intercept(w, v, f, speed, &objects) };
            let passed = f - blocked;
            if passed > 0 {
                out.insert(w, passed);
                flux.push((w, below, passed));
                if !supported {
                    *momentum.entry(below).or_default() += i32::from(passed) * speed;
                }
            }
            if blocked > 0 {
                stopped.insert(w);
            } else if v > passed && !supported {
                *momentum.entry(w).or_default() += i32::from(v - passed) * speed;
            }
        }
        let moved = self.apply(&flux, changed);
        let mut down = FastMap::default();
        for (w, impulse) in momentum {
            let v = self.vol(w);
            if v == 0 || stopped.contains(&w) {
                continue;
            }
            let below = w - IVec3::Y;
            if self.face(world, w, IVec3::NEG_Y) > 0 && self.vol(below) < self.cap(world, below) {
                let speed = (impulse / i32::from(v)).clamp(1, LIMIT);
                down.insert(w, speed as u16);
            } else if impulse > 0 {
                self.landings.insert(w, impulse / 3000);
            }
        }
        for &w in self.down.keys().chain(down.keys()) {
            if self.down.contains_key(&w) != down.contains_key(&w) {
                changed.push(pk(w, 0));
                for d in [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
                    if down.contains_key(&(w + d)) {
                        self.render_dirty.insert(key(w + d));
                    }
                }
            }
        }
        // A steady stream can have exactly as much leave as arrived. It
        // must still advance on the next step and carry its momentum.
        for &w in out.keys() {
            self.active.insert(key(w));
        }
        for &w in down.keys() {
            self.active.insert(key(w));
        }
        self.down = down;
        moved
    }
}
