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
/// Rule 16: a parcel of falling water is a cube 5 cm across where the
/// flow allows, and a cell sheds at most this many in a step.
const DROP_UNITS: u16 = 8;
const DROPS_PER_CELL: u16 = 8;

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

    /// A mass in kilograms whose velocity changed by `change` (what it
    /// had less what it left with, m/s) on the body at `at`.
    pub(super) fn push(&mut self, body: &VoxelBody, at: Vec3, change: Vec3, mass: f32) {
        let arm = (at - body.com_world()) * crate::voxel_size_m();
        let impulse = change * mass;
        self.impulse += impulse;
        self.angular += arm.cross(impulse);
        self.relative_work += mass * change.length_squared();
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
struct Section {
    edge: i32,
    along_x: bool,
    cubes: i32,
    /// One bit per wet row, only needed at a constriction.
    mask: Option<Box<[u16]>>,
}
impl Section {
    fn new(v: u16, along_x: bool) -> Self {
        let edge = 2 * crate::res();
        let cubes = (i32::from(v) * edge.pow(3) + i32::from(FULL) / 2) / i32::from(FULL);
        Self { edge, along_x, cubes, mask: None }
    }
    fn rank(&self, x: i32, z: i32) -> i32 {
        let centre = |x: i32| if x >= self.edge / 2 { 2 * x - self.edge } else { self.edge - 1 - 2 * x };
        let (major, minor) = if self.along_x { (z, x) } else { (x, z) };
        centre(major) * self.edge + centre(minor)
    }
    fn rows(&self, x: i32, z: i32) -> u16 {
        if let Some(mask) = &self.mask {
            return mask[(x + z * self.edge) as usize];
        }
        let depth = (self.cubes - self.rank(x, z) * self.edge).clamp(0, self.edge);
        (((1u32 << depth) - 1) << (self.edge - depth)) as u16
    }

    /// Visit lanes from the middle of the opening outwards, in the
    /// same order as `rank` on a free sheet. Spend volume only on air
    /// and water. Clipping a full-width section after allocating volume
    /// would put some of the water inside a solid lip.
    fn fit(&mut self, world: &World, w: IVec3, opening: Option<Passage>) {
        let n = self.edge;
        let origin = w * n;
        let Passage { lo, hi } = opening.unwrap_or(Passage { lo: origin, hi: origin + n });
        let span = hi - lo;
        let lane = |i: i32, len: i32| len / 2 + if i % 2 == 0 { i / 2 } else { -(i / 2) - 1 };
        let mut mask = vec![0u16; (n * n) as usize];
        let mut left = self.cubes;
        let (u, v) = if self.along_x { (0, 2) } else { (2, 0) };
        'lanes: for major in 0..span[v] {
            for minor in 0..span[u] {
                let mut p = lo;
                p[u] += lane(minor, span[u]);
                p[v] += lane(major, span[v]);
                let i = ((p.x - origin.x) + n * (p.z - origin.z)) as usize;
                for y in (lo.y..hi.y).rev() {
                    p.y = y;
                    if matches!(world.material(p), AIR | WATER) {
                        mask[i] |= 1 << (y - origin.y);
                        left -= 1;
                        if left == 0 {
                            break 'lanes;
                        }
                    }
                }
            }
        }
        self.mask = Some(mask.into_boxed_slice());
        self.cubes -= left;
    }
}

struct Target<'a> {
    body: &'a VoxelBody,
    lo: IVec3,
    hi: IVec3,
}

impl Water {
    pub(crate) fn set_rule(&mut self, rev: u8) {
        self.resolved_spray = rev >= 13;
        self.level_tops = rev >= 17;
        self.display_apart = rev >= 18;
        if self.fit_outlets != (rev >= 12) {
            self.fit_outlets = rev >= 12;
            for &w in self.down.keys() {
                self.render_dirty.insert(key(w));
                let (c, i) = Self::chunk_of(w);
                if let Some(ch) = self.chunks.get_mut(&c) {
                    ch.shown[i] = super::UNSHOWN;
                }
            }
        }
        if self.drops != (rev >= 16) {
            self.drops = rev >= 16;
            // what was drawn as a falling sheet is ordinary water again
            for &w in self.down.keys() {
                self.render_dirty.insert(key(w));
                self.active.insert(key(w));
                let (c, i) = Self::chunk_of(w);
                if let Some(ch) = self.chunks.get_mut(&c) {
                    ch.shown[i] = super::UNSHOWN;
                }
            }
        }
        let enabled = rev >= 10;
        if enabled == self.coupled {
            return;
        }
        self.coupled = enabled;
        for c in self.chunks.values_mut() {
            c.geo.fill(UNKNOWN);
            c.shown.fill(super::UNSHOWN);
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
        let seeds: Vec<_> = self.flow.iter().filter_map(|(&p, v)| (v.x != 0 || v.z != 0).then_some(p)).collect();
        // Each column of water that moves as one is found from every seed
        // in it alike, and shares out only its own current: the columns are
        // found many at a time and dealt with in the order of their seeds.
        let found = self.columns(world, &seeds);
        let mut done = FastSet::default();
        let mut columns = vec![];
        for (seed, found) in seeds.into_iter().zip(found) {
            if let Some((lo, hi)) = found {
                if done.insert((seed.x, lo, seed.z)) {
                    columns.push((seed.with_y(lo), hi));
                }
            }
        }
        let share = |&(lo, hi): &(IVec3, i32)| -> Vec<IVec3> {
            let mut momentum = IVec3::ZERO;
            let mut mass = 0i64;
            for y in lo.y..=hi {
                let p = lo.with_y(y);
                mass += i64::from(self.vol(p));
                if let Some(f) = self.flow.get(&p) {
                    momentum += *f;
                }
            }
            let mut assigned = IVec3::ZERO;
            let mut volume = 0i64;
            let mut out = Vec::with_capacity((hi - lo.y + 1) as usize);
            for y in lo.y..=hi {
                volume += i64::from(self.vol(lo.with_y(y)));
                let share = (momentum.as_i64vec3() * volume / mass).as_ivec3();
                out.push(share - assigned);
                assigned = share;
            }
            out
        };
        let shares: Vec<Vec<IVec3>> = if columns.len() < 256 {
            columns.iter().map(share).collect()
        } else {
            use rayon::prelude::*;
            crate::gen::tick_workers().install(|| columns.par_iter().with_min_len(64).map(share).collect())
        };
        for ((lo, _), shares) in columns.into_iter().zip(shares) {
            for (y, d) in (lo.y..).zip(shares) {
                let f = self.flow.entry(lo.with_y(y)).or_default();
                f.x = d.x;
                f.z = d.z;
            }
        }
    }

    /// [`show::Reader::column`] of every seed.
    fn columns(&mut self, world: &World, seeds: &[IVec3]) -> Vec<Option<(i32, i32)>> {
        let one = |reader: &show::Reader, seed: IVec3| reader.column(seed).ok();
        let found: Vec<Option<Option<(i32, i32)>>> = if seeds.len() < 512 {
            let reader = show::Reader::new(self);
            seeds.iter().map(|&seed| one(&reader, seed)).collect()
        } else {
            use rayon::prelude::*;
            let water = &*self;
            crate::gen::tick_workers().install(|| {
                seeds
                    .par_chunks(256)
                    .flat_map_iter(|part| {
                        let reader = show::Reader::new(water);
                        part.iter().map(move |&seed| one(&reader, seed)).collect::<Vec<_>>()
                    })
                    .collect()
            })
        };
        seeds
            .iter()
            .zip(found)
            .map(|(&seed, found)| {
                found.unwrap_or_else(|| loop {
                    // (a cell whose ground was not looked at before)
                    match show::Reader::new(self).column(seed) {
                        Ok(found) => break found,
                        Err(cell) => {
                            self.geo(world, cell);
                        }
                    }
                })
            })
            .collect()
    }

    fn along_x(&self, w: IVec3) -> bool {
        let n = |d| i32::from(self.down.contains_key(&(w + d))) + i32::from(self.down.contains_key(&(w - d)));
        n(IVec3::X) > n(IVec3::Z)
    }

    pub(crate) fn in_fall(&self, p: Vec3) -> bool {
        self.down.contains_key(&wcell(p.floor().as_ivec3()))
    }

    fn section(&mut self, world: &World, w: IVec3, v: u16, along_x: bool) -> Section {
        let mut shape = Section::new(v, along_x);
        if self.fit_outlets && shape.cubes > 0 && self.geo(world, w).partial {
            shape.fit(world, w, self.passages.get(&w).copied());
        }
        shape
    }

    pub(super) fn falling_writes(&mut self, world: &World, w: IVec3, writes: &mut Vec<(IVec3, MaterialId)>) -> bool {
        if !self.down.contains_key(&w) {
            return false;
        }
        let v = self.vol(w);
        let along_x = self.along_x(w);
        let code = u32::from(0x8000 | (u16::from(along_x) << 10) | v);
        let (c, i) = Self::chunk_of(w);
        let ch = self.chunks.get_or_new(c);
        if ch.shown[i] == code {
            return true;
        }
        ch.shown[i] = code;
        let shape = self.section(world, w, v, along_x);
        let n = shape.edge;
        for z in 0..n {
            for x in 0..n {
                let rows = shape.rows(x, z);
                for y in 0..n {
                    let p = w * n + IVec3::new(x, y, z);
                    let m = world.material(p);
                    if m != AIR && m != WATER {
                        continue;
                    }
                    let target = if rows & (1 << y) != 0 && self.passages.get(&w).is_none_or(|c| c.contains(p)) { WATER } else { AIR };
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
    fn intercept(&mut self, world: &World, w: IVec3, v: u16, units: u16, velocity: i32, objects: &[Target<'_>]) -> u16 {
        let mut candidates = objects.iter().filter(|o| w.cmpge(o.lo).all() && w.cmple(o.hi).all()).peekable();
        if candidates.peek().is_none() {
            return 0;
        }
        let shape = self.section(world, w, v, self.along_x(w));
        let n = shape.edge;
        let mut covered = 0;
        let speed = velocity as f32 * 0.001;
        let dv = Vec3::NEG_Y * n as f32;
        for z in 0..n {
            for x in 0..n {
                let wet = shape.rows(x, z);
                let depth = wet.count_ones() as i32;
                if depth == 0 {
                    continue;
                }
                let top = 16 - wet.leading_zeros() as i32;
                let start = (w * n + IVec3::new(x, top, z)).as_vec3() + Vec3::new(0.5, 0., 0.5);
                let mut nearest = top as f32 / n as f32;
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

    /// Rule 16. Water with nothing under it is in free fall: it leaves the
    /// grid as parcels through the open part of the cell's floor, at the
    /// speed the water over it presses it out with and with the speed it
    /// ran in sideways. From there each parcel is on its own (see
    /// [`Water::contacts`]) until it lands.
    fn shed(&mut self, world: &World, w: IVec3, v: u16, before: &FastMap<IVec3, IVec3>, changed: &mut Vec<u64>) -> u64 {
        let n = 2 * crate::res();
        let origin = w * n;
        let clear = |p: IVec3| matches!(world.material(p), AIR | WATER);
        let mut lanes = Vec::with_capacity((n * n) as usize);
        for z in 0..n {
            for x in 0..n {
                if clear(origin + IVec3::new(x, 0, z)) && clear(origin + IVec3::new(x, -1, z)) {
                    lanes.push((x, z));
                }
            }
        }
        if lanes.is_empty() {
            return 0;
        }
        let cm = crate::voxel_size_m();
        let head = self.surface(world, w).map_or(0.0, |s| (s - w.y as f32) * 0.2).max(0.02);
        let speed = (2.0 * crate::physics::GRAVITY_MS2 * head).sqrt().min(f32::from(super::MAX_FALL_SPEED) * 0.001);
        // what crosses the open part of the floor in one step of the water
        let step = 2.0 * crate::sim::DT as f32;
        let through = f32::from(FULL) * lanes.len() as f32 / (n * n) as f32 * speed * step / 0.2;
        let f = v.min((through.ceil() as u16).max(1));
        // It runs on at the speed it had in the cell it came out of: what
        // crossed the face in the last step over the water that stood
        // there. An empty cell tells nothing: anything crosses it in a step.
        let mut run = Vec3::ZERO;
        if let Some(&d) = before.get(&w) {
            for axis in [0, 2] {
                if d[axis] != 0 {
                    let mut back = IVec3::ZERO;
                    back[axis] = -d[axis].signum();
                    let stood = i32::from(self.vol(w + back)).max(d[axis].abs()).max(i32::from(UNIT));
                    run[axis] = d[axis] as f32 / stood as f32 * (0.5 * super::FLOW_MS_PER_UNIT * f32::from(FULL));
                }
            }
        }
        let parcels = f.div_ceil(DROP_UNITS).clamp(1, DROPS_PER_CELL);
        for i in 0..parcels {
            let units = f / parcels + u16::from(i < f % parcels);
            let h = crate::rng::hash2((self.now as u32).wrapping_mul(0x9E37_79B9) ^ i as u32, w.x ^ (w.y << 11), w.z);
            let (x, z) = lanes[h as usize % lanes.len()];
            // Under the floor, where it is out of the water of the cell,
            // and as far on as it gets in a part of the step: the water
            // leaves all the time, not once a step.
            let mut down = 0.01 + ((h >> 8) & 0xff) as f32 / 256.0 * speed * step / cm;
            if (1..=down as i32 + 1).any(|y| world.material(origin + IVec3::new(x, -y, z)) != AIR) {
                down = 0.01;
            }
            let from = origin.as_vec3() + Vec3::new(x as f32 + 0.5, -down, z as f32 + 0.5);
            let stir = Vec3::new(((h >> 16) & 0xff) as f32 / 255.0 - 0.5, 0.0, (h >> 24) as f32 / 255.0 - 0.5) * (0.25 * speed.min(1.5));
            let launch = self.now;
            let drop = Flight { units, from, vel: (run + stir - Vec3::Y * speed) / cm, launch, land: launch, src: Flight::EXTERNAL, to: Flight::EXTERNAL };
            // (where it lands is foretold for all of them, see `fall`)
            self.flights.push(drop);
        }
        self.set_vol(w, v - f);
        self.total -= i64::from(f);
        self.wake(w);
        self.render_dirty.insert(key(w));
        changed.push(pk(w, 0));
        u64::from(f)
    }

    /// The active set is ordered by x, y, z. Each column is therefore
    /// visited bottom up even at negative coordinates. Only the outflow
    /// budget is forwarded to the next cell. A parcel moves at most once.
    pub(super) fn fall(&mut self, world: &World, act: &[IVec3], bodies: &[VoxelBody], before: &FastMap<IVec3, IVec3>, changed: &mut Vec<u64>) -> u64 {
        let mut shed = 0;
        let airborne = self.flights.len();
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
            if self.drops && self.vol(below) == 0 {
                shed += self.shed(world, w, v, before, changed);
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
            let blocked = if supported { 0 } else { self.intercept(world, w, v, f, speed, &objects) };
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
        Flight::forecast_all(self.flights[airborne..].iter_mut().collect(), world, self.now);
        let moved = self.apply(&flux, changed) + shed;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::STONE;

    #[test]
    fn the_open_half_of_a_channel_carries_the_whole_load() {
        let n = 2 * crate::res();
        let w = IVec3::splat(1);
        let origin = w * n;
        for side in [0, 1] {
            let mut world = World::with_chunks(IVec3::splat(2));
            let stone = origin + IVec3::X * ((1 - side) * n / 2);
            world.fill_box(stone, stone + IVec3::new(n / 2, n, n), STONE);
            let blade_origin = origin + IVec3::X * (side * n / 2);
            let blade: Vec<_> = (0..n).flat_map(|z| (0..n / 2).map(move |x| (blade_origin + IVec3::new(x, 0, z), STONE))).collect();
            let body = VoxelBody::from_world_cells(3, &blade);
            let objects = [Target { body: &body, lo: w, hi: w }];
            let mut water = Water::new();
            let incoming = UNIT;
            let stopped = water.intercept(&world, w, FULL / 2, incoming, 3000, &objects);
            let impulse = water.impacts[&body.id].impulse;
            assert_eq!(stopped, incoming);
            assert!((impulse - Vec3::NEG_Y * 3.).length() < 0.001, "{side}: {impulse}");
        }
    }
}
