//! A tick of what nature does ([`crate::nature`]) and of the loads on what
//! is built ([`crate::strain`]).

use super::*;
use crate::bits::{self, Bits, ALL, NONE};
use crate::fasthash::FastMap;
use crate::material::{blocks_ray, ids, is_foliage, is_water};
use crate::nature::{Event, Flash, AIR_KG_M3};
use crate::physics::Flow;
use crate::rng::{hash2, unit, value_noise3, NoiseWalk};
use crate::strain::{Break, Goes, Moment, Whole};
use crate::world::{Chunk, Patch, BRICK, BRICKS_PER_AXIS, CHUNK};
use crate::{BRICK_M, VOXEL_M};

/// Seconds that the earth of a slide goes on flowing: shaken apart it slides
/// on itself with a fraction of the friction it has at rest. A clod that has
/// hardly moved for so long beds in before.
const FLOWS_S: u64 = 12;
const BEDS_S: f32 = 0.25;
/// A slide comes down in about so many pieces, none smaller than this,
/// metres. What would be less than this share of one goes with its neighbours.
const CLODS: f32 = 90.0;
const CLOD_M: f32 = 0.5;
const SLIVER: f32 = 0.35;
/// Snow is laid on so many columns of chunks a tick at most: often enough for
/// it to grow, and not to come down in slabs.
const SNOW_COLUMNS: f32 = 110.0;
/// It comes in waves so far from each other, metres.
const SNOW_WAVE_M: f64 = 26.0;
/// Snow holds to itself on slopes so steep, cells up to a cell across: it
/// ends in a slope at an edge, and on a twig there is no room for any.
const SNOW_STANDS: i32 = 2;
/// The wind moves what lies on the ground if it pushes with this much of its
/// weight.
const STIRS: f32 = 0.2;
/// The lift of a piece close to the ground, to the pressure on its plan.
const LIFTS: f32 = 0.35;
/// The share of its full wind that something close behind a wall gets, and
/// how far behind it that is over, metres.
const LEE_M: f32 = 4.0;
/// The share of what is left of the wind behind a wall that gets indoors.
const DRAUGHT: f32 = 0.15;

/// Something big on its way out of the land: it is cut out and built on
/// another thread, which takes a fixed number of ticks.
pub(super) struct Loosening {
    at: u64,
    built: crate::crew::Task<(Prepared, Vec3)>,
    /// What has changed since in the land it goes by.
    since: Vec<crate::world::Swap>,
    /// It is the slide that began at this tick.
    slide: Option<u64>,
    /// It stood on the ground, and goes like this.
    goes: Option<(Whole, Goes)>,
    /// How many times it was parted anew.
    parted: usize,
}

/// What came or went that is solid.
fn solid_swaps(changes: &[ChangeSet]) -> impl Iterator<Item = crate::world::Swap> + '_ {
    changes.iter().flat_map(|cs| cs.by_brick().iter().copied().filter(crate::support::search::solid).collect::<Vec<_>>())
}

impl Loosening {
    /// Can it leave the land in this tick, if it is to?
    pub(super) fn ready(&mut self, tick: u64) -> bool {
        self.at > tick || self.built.done()
    }
}

impl Sim {
    pub(super) fn nature_event(&mut self, event: &Event, w: &mut TickWork) -> Outcome {
        if !event.valid() {
            return Outcome::Rejected;
        }
        let r = |m: f32| IVec3::splat((m / VOXEL_M) as i32);
        match event {
            Event::Lightning { at } => {
                self.ensure(*at - r(9.0), *at + r(9.0), w);
                self.lightning(*at, w);
            }
            Event::Slide { at, radius, .. } => self.ensure(*at - r(*radius * 1.5 + 2.0), *at + r(*radius * 1.5 + 2.0), w),
            Event::Flood { a, b, .. } => self.ensure(a.min(*b) - r(2.0), a.max(*b) + r(2.0), w),
            Event::Calm => self.loosening.retain(|l| l.slide.is_none()),
            _ => {}
        }
        self.nature.begin(event.clone(), self.tick);
        Outcome::Applied
    }

    pub(super) fn nature_phase(&mut self, w: &mut TickWork) {
        w.lap(Part::Edit);
        if self.nature.still() && self.loosening.is_empty() && self.heaping.is_none() && !self.strain.on() {
            return;
        }
        self.nature.pass(self.tick);
        let live: Vec<_> = self.nature.live.iter().map(|l| (l.since, l.event.clone())).collect();
        for (since, event) in live {
            let t = (self.tick - since) as f32 * DT as f32;
            match event {
                Event::Flood { a, b, m3_s, seconds } => self.flood(a, b, m3_s * (t / 3.0).min((seconds - t) / 3.0).clamp(0.0, 1.0)),
                Event::Snow { at, radius, depth, seconds } => self.snow(at, radius, depth, seconds, self.tick - since, w),
                // (one that came with a save sets off once more)
                Event::Slide { at, radius, depth, snow } if self.loosening.iter().all(|l| l.slide != Some(since)) => {
                    let land = self.world.snapshot();
                    let bricks = std::f32::consts::PI * radius * radius * depth * 0.7 / BRICK_M.powi(3);
                    let seed = hash2(since as u32, at.x, at.z);
                    let encode = self.encode_bodies;
                    let build = move || {
                        let (parts, down) = slide(&land, at, radius, depth, snow, seed);
                        let mut p = Prepared::new(&land, &parts);
                        if encode {
                            p.encode();
                        }
                        (p, down)
                    };
                    self.loosening.push(Loosening {
                        at: self.tick + 8 + bricks as u64 / 1_500,
                        built: crate::crew::Task::new(build),
                        since: vec![],
                        slide: Some(since),
                        goes: None,
                        parted: 0,
                    });
                }
                _ => {}
            }
        }
        w.lap(Part::Water);
        self.let_loose(w);
        self.heap_up(w);
        w.lap(Part::Support);
        self.strain_phase(w);
        w.lap(Part::Support);
    }

    /// What was cut out ahead leaves the land when its time has come.
    fn let_loose(&mut self, w: &mut TickWork) {
        while let Some(i) = self.loosening.iter().position(|l| l.at <= self.tick) {
            let mut l = self.loosening.remove(i);
            let (mut ready, down) = l.built.wait();
            let mut since = std::mem::take(&mut l.since);
            since.extend(solid_swaps(&w.changes));
            if l.parted < super::PARTED_MOST && ready.is_to_be_parted(&since) {
                l.at = self.tick + publish_delay(ready.cells);
                l.parted += 1;
                if let Some((whole, _)) = &l.goes {
                    self.strain.put_off(whole, l.at);
                }
                let (land, encode) = (self.world.snapshot(), self.encode_bodies);
                l.built = crate::crew::Task::new(move || (ready.after(&land, &since, encode), down));
                self.loosening.push(l);
                continue;
            }
            ready.follow(&self.world, &since);
            let first = self.bodies.len();
            if let Some(cs) = self.publish(ready) {
                self.changed(cs, w);
            }
            if let Some((whole, goes)) = l.goes {
                self.strain.has_left(&whole);
                for b in &mut self.bodies[first..] {
                    b.linvel += goes.slides + goes.spin.cross(b.com_world() - goes.about) * VOXEL_M;
                    b.angvel += goes.spin;
                }
            }
            let Some(slide) = l.slide else { continue };
            self.nature.live.retain(|l| l.since != slide || !matches!(l.event, Event::Slide { .. }));
            for b in &mut self.bodies[first..] {
                (b.linvel, b.angvel, b.fall) = (down * 1.4, Vec3::ZERO, None);
                self.nature.flowing.push(crate::nature::Clod { id: b.id, until: self.tick + FLOWS_S * u64::from(TICK_HZ), tries: 0 });
            }
        }
    }

    /// What changed in this tick, for what goes by the land as it was and for
    /// the loads.
    pub(super) fn note_changes(&mut self, w: &TickWork) {
        if !self.loosening.is_empty() {
            let news: Vec<_> = solid_swaps(&w.changes).collect();
            self.loosening.iter_mut().for_each(|l| l.since.extend(&news));
        }
        self.strain.hear(&w.changes);
    }

    /// Bring in `rate` cubic metres a second along a line.
    fn flood(&mut self, a: IVec3, b: IVec3, rate: f32) {
        let whole = |t: u64| (f64::from(rate) * 1e3 * DT * t as f64) as u64;
        let litres = whole(self.tick + 1) - whole(self.tick);
        if litres == 0 {
            return;
        }
        let span = (b - a).as_vec3();
        let n = ((span.length() * VOXEL_M / 0.8) as u64).clamp(1, 48).min((litres / 4).max(1));
        for k in 0..n {
            let p = a + (span * ((k as f32 + 0.5) / n as f32)).as_ivec3();
            // out of the ground, if it is in it
            let up = (0..6 * CHUNK).map(|y| p + IVec3::Y * y).find(|&p| !blocks_ray(self.world.material(p)));
            let share = litres / n + u64::from(k < litres % n);
            if let Some(p) = up {
                self.water.pump(&self.world, p, false, share.min(u16::MAX.into()) as u16);
            }
        }
    }

    /// A tick of snow: some columns of chunks get their part of the layer.
    fn snow(&mut self, at: IVec3, radius: f32, depth: f32, seconds: f32, age: u64, w: &mut TickWork) {
        let r = (radius / VOXEL_M / CHUNK as f32).ceil() as i32;
        let c = at.div_euclid(IVec3::splat(CHUNK));
        let side = 2 * r + 1;
        // as often as it can be gone over all of it
        let ticks = (seconds * TICK_HZ as f32) as u64;
        let passes = ((ticks as f32 * SNOW_COLUMNS / (side * side) as f32) as u64).clamp(1, (depth / VOXEL_M).ceil().max(1.0) as u64);
        let long = (ticks / passes).max(1);
        let (pass, step) = (age / long, age % long);
        if pass >= passes {
            return;
        }
        // It comes in waves that go over the land. Those next to each other
        // have their turn together: with no order in it there would be a step
        // at every edge of a chunk, of as much as falls in a pass.
        let way = [(0.6, 0.8), (0.8, -0.6), (-0.28, 0.96), (0.96, 0.28)][hash2(at.x as u32, at.z, 0x5A3) as usize % 4];
        let across = (2.0 * f64::from(radius) / SNOW_WAVE_M).ceil() / f64::from(side);
        let turn = |d: IVec3| {
            let along = (f64::from(d.x) * way.0 + f64::from(d.z) * way.1) * across;
            let bent = 0.3 * f64::from(value_noise3(0x5A2, d.x as f32 / 14.0, 0.0, d.z as f32 / 14.0));
            ((along + bent).rem_euclid(1.0) * long as f64) as u64
        };
        let inside = |d: IVec3| d.x * d.x + d.z * d.z <= r * r;
        let columns: Vec<IVec3> = (0..side * side).map(|k| IVec3::new(k % side - r, 0, k / side - r)).filter(|&d| inside(d) && turn(d) == step).collect();
        let mean = self.nature.mean_wind(self.tick);
        let deep = |pass: u64| depth / VOXEL_M * pass as f32 / passes as f32;
        let world = &self.world;
        let some: Vec<&[IVec3]> = columns.chunks(4).collect();
        let patches = crate::crew::share(&some, |some| {
            let (mut heights, mut out) = (Heights::new(world, at.y), vec![]);
            for &d in some.iter() {
                // (who beside it is still to get this)
                let beside = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Z, IVec3::Z].map(|n| inside(d + n) && turn(d + n) >= step);
                lay_snow(&mut heights, c + d, beside, mean, (deep(pass), deep(pass + 1)), &mut out);
            }
            out
        });
        let patches = patches.concat();
        if !patches.is_empty() {
            let cs = self.world.write_patches(patches);
            self.changed(cs, w);
        }
    }

    /// Lightning strikes what stands out near `at`. Metal that goes down into
    /// the ground takes it there; else what it strikes bursts and may catch
    /// fire.
    fn lightning(&mut self, at: IVec3, w: &mut TickWork) {
        let Some(top) = highest(&self.world, at, 8.0) else { return };
        let grounded = leads_down(&self.world, top);
        let seed = hash2(self.tick as u32, top.x, top.z);
        let hit = top.as_vec3() + 0.5;
        let from = hit + Vec3::new(unit(seed) - 0.5, 0.0, unit(seed.wrapping_mul(0x9E37_79B1)) - 0.5) * (90.0 / VOXEL_M) + Vec3::Y * (160.0 / VOXEL_M);
        self.nature.flashes.push(Flash { from, at: hit, grounded, seed });
        if grounded {
            return;
        }
        let m = self.world.material(top);
        self.strikes.push((hit, Vec3::NEG_Y, 9e3, 0.0));
        if crate::material::fracture(m) == crate::material::Fracture::Splinter || is_foliage(m) {
            // the sap boils all the way down: bark and wood fly off in a strip
            let turn = unit(seed ^ 0x5A9) * std::f32::consts::TAU;
            let side = Vec3::new(turn.cos(), 0.0, turn.sin());
            let mut p = top;
            for _ in 0..MAX_BLOWS / 4 {
                let Some(q) = wood_below(&self.world, p, (1.1 / VOXEL_M).ceil() as i32) else { break };
                self.strikes.push((q.as_vec3() + 0.5 + side * 4.0, -side, 3.5e3, 0.0));
                p = q;
            }
        }
        for d in [IVec3::ZERO, IVec3::NEG_Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
            let cs = self.fire.ignite(&mut self.world, top + d * BRICK, self.tick);
            self.changed(cs, w);
        }
    }

    /// The loads on what is built, and what breaks under them.
    fn strain_phase(&mut self, w: &mut TickWork) {
        if !self.strain.on() {
            return;
        }
        let (tick, world, nature, water, bodies) = (self.tick, &self.world, &self.nature, &self.water, &self.bodies);
        let weights = || {
            let on = |b: &crate::body::VoxelBody| {
                let foot = b.com_world().with_y(b.world_aabb().0.y - 0.5);
                (foot, f64::from(b.mass.mass_kg * crate::physics::GRAVITY_MS2))
            };
            bodies.iter().filter(|b| b.sleeping).map(on).collect()
        };
        let flow = |lo: Vec3, hi: Vec3| {
            let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5 + 0.5 / VOXEL_M);
            let mut runs = vec![];
            for k in 0..16 {
                let turn = k as f32 / 16.0 * std::f32::consts::TAU;
                let out = Vec3::new(turn.cos(), 0.0, turn.sin());
                let p = mid + out * half / out.abs().max_element();
                runs.extend((0..6).map(|h| water.current(world, p.with_y(lo.y + (h as f32 * 0.4 + 0.2) / VOXEL_M))).filter(|v| *v != Vec3::ZERO));
            }
            runs.iter().sum::<Vec3>() / runs.len().max(1) as f32
        };
        let natural = self.stream.as_ref().map(|s| s.land());
        if let Some(at) = self.stream.as_ref().and_then(|s| s.focus()).filter(|p| nature.threatens(p.as_vec3(), tick)) {
            self.strain.mind_trees(world, at);
        }
        self.strain.follow(tick, world, natural, weights, flow, |p| nature.threatens(p, tick));
        let air = |p: Vec3| {
            let a = nature.air(p, tick);
            (a.wind, a.drop)
        };
        let breaks = self.strain.load(tick, world, &Moment { shake: nature.shake(tick), air: &air });
        // (all that cracks in a tick is taken out at once)
        let mut broken: Vec<Vec<(IVec3, MaterialId)>> = vec![];
        for b in breaks {
            match b {
                Break::Cells(mut cells, away) => {
                    cells.retain(|(p, m)| self.world.material(*p) == *m);
                    self.fracture(&cells, |p| (p, away));
                    let Some(&(at, material)) = cells.get(cells.len() / 2) else { continue };
                    let energy = crate::impact::spent(&cells);
                    self.blows.push(crate::impact::Blow { at: at.as_vec3() + 0.5, energy, material, broken: cells.len() as u32 });
                    broken.push(cells);
                }
                Break::Pane(at, way, energy) => self.strikes.push((at, way, energy, 0.0)),
                Break::Loose(whole, goes, after) => {
                    let (land, encode) = (self.world.snapshot(), self.encode_bodies);
                    let of = whole.clone();
                    let build = move || {
                        let mut p = Prepared::new(&land, &[of.cells(&land)]);
                        if encode {
                            p.encode();
                        }
                        (p, Vec3::ZERO)
                    };
                    self.loosening.push(Loosening {
                        at: tick + after,
                        built: crate::crew::Task::new(build),
                        since: vec![],
                        slide: None,
                        goes: Some((whole, goes)),
                        parted: 0,
                    });
                }
            }
        }
        if !broken.is_empty() {
            let broken: Vec<&[_]> = broken.iter().map(Vec::as_slice).collect();
            self.take_out_broken(&broken, w);
        }
    }

    /// The share of the wind that gets to `at` past what stands upwind. It
    /// comes down again behind a wall, but not under a roof.
    pub fn shelter(&self, at: Vec3, wind: Vec3) -> f32 {
        let Some(way) = wind.with_y(0.0).try_normalize() else { return 1.0 };
        let step = -way * BRICK as f32;
        let stops = |p: Vec3| self.world.brick(p.floor().as_ivec3().div_euclid(IVec3::splat(BRICK))).is_some_and(|b| b.solid_count() >= 128);
        // (what it lies against itself is not in the way of the air)
        let near = (1..=(2.0 * LEE_M / BRICK_M) as i32).find(|&k| stops(at + step * k as f32));
        let Some(k) = near else { return 1.0 };
        let roofed = (1..=(1.5 * LEE_M / BRICK_M) as i32).any(|k| stops(at + Vec3::Y * (k * BRICK) as f32));
        (1.0 - (-(k as f32) * BRICK_M / LEE_M).exp()) * if roofed { DRAUGHT } else { 1.0 }
    }

    /// The wind on somebody of so much height who stands at `at`: how it
    /// would carry them along, m/s², and up.
    pub fn wind_push(&self, at: Vec3) -> Vec3 {
        if self.nature.still() {
            return Vec3::ZERO;
        }
        let air = self.nature.air(at, self.tick);
        let wind = air.wind * 0.8 * self.shelter(at, air.wind);
        // 0.6 m² of a grown-up of 80 kg
        wind * wind.length() * (0.5 * AIR_KG_M3 * 0.65 / 80.0)
    }

    /// The wind and the shaking ground move what is loose.
    pub(super) fn stir_bodies(&mut self) {
        let shake = self.nature.shake(self.tick);
        let shaking = shake != glam::DVec3::ZERO;
        if shaking || self.shaken {
            self.rigid.set_gravity(Vec3::NEG_Y * crate::physics::GRAVITY_MS2 - shake.as_vec3());
            // (what lies still is woken by what could move it)
            if shake.length() > 0.12 {
                self.rigid.rouse();
            }
            self.shaken = shaking;
        }
        for c in &mut self.nature.flowing {
            let Ok(i) = self.bodies.binary_search_by_key(&c.id, |b| b.id) else { continue };
            let b = &self.bodies[i];
            // (what has come to rest is not shaken apart any more)
            if b.sleeping || b.drowsy_s > BEDS_S {
                c.until = c.until.min(self.tick);
            }
            self.rigid.flow(b, if c.until > self.tick { Flow::Runs } else { Flow::Lies });
        }
        if self.nature.still() {
            return;
        }
        let g = crate::physics::GRAVITY_MS2;
        let mut pushes = vec![];
        // (no gust is stronger than this)
        let mean = self.nature.mean_wind(self.tick).length() * 2.0;
        let vortices: Vec<_> = self.nature.vortices(self.tick).collect();
        for b in &self.bodies {
            let weight = b.mass.mass_kg * g;
            let speed = b.linvel.length();
            if mean < 1.0 && vortices.is_empty() {
                continue;
            }
            let (lo, hi) = b.world_aabb();
            let at = (lo + hi) * 0.5;
            let near = |v: &crate::nature::Vortex| ((at - v.at) * VOXEL_M).with_y(0.0).length() < 12.0 * v.radius;
            if b.sleeping && !vortices.iter().any(near) {
                let size = (hi - lo) * VOXEL_M;
                if 0.7 * mean * mean * size.length_squared() < STIRS * weight {
                    continue;
                }
            }
            let air = self.nature.air(at, self.tick);
            let rel = air.wind * 0.85 - b.linvel;
            let fast = rel.length();
            let ext = (hi - lo) * VOXEL_M;
            let seen = match self.silhouettes.get(&b.id) {
                Some(&(revision, seen)) if revision == b.revision => seen,
                _ => {
                    let seen = b.silhouette();
                    self.silhouettes.insert(b.id, (b.revision, seen));
                    seen
                }
            };
            let faces = (b.rot.inverse() * rel / fast.max(1e-3)).abs().dot(seen);
            // close to the ground the air goes over it faster than under it,
            // which lifts it
            let under = (1..=4).find(|&k| blocks_ray(self.world.material(at.with_y(lo.y - k as f32 * (hi.y - lo.y) * 0.25).floor().as_ivec3())));
            let lies = under.map_or(0.0, |k| 1.25 - 0.25 * k as f32);
            let lift = LIFTS * lies * (b.rot.inverse() * Vec3::Y).abs().dot(seen) * rel.with_y(0.0).length_squared();
            let push = 0.5 * AIR_KG_M3 * (1.15 * faces * fast * rel + Vec3::Y * lift);
            let most = push.length();
            if most < if speed > 0.4 { 0.01 } else { STIRS } * weight {
                continue;
            }
            let push = push * self.shelter(at, air.wind);
            if speed <= 0.4 && push.length() < STIRS * weight {
                continue;
            }
            // it never pushes in the very middle: things tumble
            let h = hash2(b.id as u32, (self.tick / 14) as i32, 0x70B);
            let off = Vec3::new(unit(h), unit(h.wrapping_mul(0x9E37_79B1)), unit(h.wrapping_mul(0x85EB_CA6B))) - 0.5;
            // (no more than stops it against the air within the tick)
            let push = push.clamp_length_max(b.mass.mass_kg * fast * TICK_HZ as f32 * 0.5);
            pushes.push((b.id, push, (off * ext * 0.35).cross(push)));
        }
        if self.silhouettes.len() > 2 * self.bodies.len() + 64 {
            let bodies = &self.bodies;
            self.silhouettes.retain(|id, _| bodies.binary_search_by_key(id, |b| b.id).is_ok());
        }
        for (id, force, torque) in pushes {
            self.rigid.press(id, force, torque);
        }
    }
}

/// What snow lands on in a column of chunks and one cell round it: by x + 1 +
/// [`WIDE`] (z + 1). Looked for from `from` + 80 m down.
struct Tops {
    /// The highest cells and what they are of.
    top: Box<[(i32, MaterialId); WIDE * WIDE]>,
    /// The highest cells but for leaves.
    ground: Box<[i32; WIDE * WIDE]>,
}

const WIDE: usize = CHUNK as usize + 2;
const NONE_THERE: i32 = i32::MIN;

fn chunks_down(world: &World, cx: i32, cz: i32, from: i32) -> impl Iterator<Item = (i32, &Chunk)> + '_ {
    let mid = from.div_euclid(CHUNK);
    let (up, down) = ((80.0 / VOXEL_M) as i32 / CHUNK, (60.0 / VOXEL_M) as i32 / CHUNK);
    world.chunks.down(cx, cz, mid + up, mid - down).filter(|(_, c)| !(c.is_collapsed() && c.brick(0).solid_count() == 0))
}

impl Tops {
    fn of(world: &World, cx: i32, cz: i32, from: i32) -> Self {
        let mut out = Self { top: Box::new([(NONE_THERE, AIR); WIDE * WIDE]), ground: Box::new([NONE_THERE; WIDE * WIDE]) };
        let last = CHUNK as usize - 1;
        let row = |z: usize| std::array::from_fn(|k| if k == z { u32::MAX } else { 0 });
        out.look(world, (cx, cz), (0, 0), [u32::MAX; CHUNK as usize], from);
        out.look(world, (cx, cz), (-1, 0), [1 << last; CHUNK as usize], from);
        out.look(world, (cx, cz), (1, 0), [1; CHUNK as usize], from);
        out.look(world, (cx, cz), (0, -1), row(last), from);
        out.look(world, (cx, cz), (0, 1), row(0), from);
        out
    }

    /// The columns of cells `open` (a word for each z) of the column of
    /// chunks `d` from `c`.
    fn look(&mut self, world: &World, c: (i32, i32), d: (i32, i32), open: [u32; CHUNK as usize], from: i32) {
        let n = BRICKS_PER_AXIS;
        let place = |x: i32, z: i32| (x + 1 + d.0 * CHUNK + WIDE as i32 * (z + 1 + d.1 * CHUNK)) as usize;
        // (those where nothing was met yet, and those with leaves at most)
        let (mut sky, mut open) = (open, open);
        for (cy, chunk) in chunks_down(world, c.0 + d.0, c.1 + d.1, from) {
            for slot in (0..n).rev().flat_map(|by| (0..n * n).map(move |i| IVec3::new(i % n, by, i / n))) {
                let foot = slot * BRICK;
                let rows = foot.z as usize..(foot.z + BRICK) as usize;
                if open[rows.clone()].iter().all(|w| w >> foot.x & 0xFF == 0) {
                    continue;
                }
                let brick = chunk.brick((slot.x + n * (slot.y + n * slot.z)) as usize);
                if *brick == crate::world::Brick::Empty {
                    continue;
                }
                let hits = brick.bits_where(&|m| blocks_ray(m) || is_water(m));
                let bare = bits::less(&hits, &brick.bits_where(&is_foliage));
                for (row, (&all, &bare)) in rows.zip(hits.iter().zip(&bare)).filter(|(_, (all, _))| **all != 0) {
                    for y in (0..BRICK).rev() {
                        let cells = |w: u64, open: u32| (w >> (8 * y) & 0xFF) as u32 & open >> foot.x & 0xFF;
                        let (mut met, mut land) = (cells(all, sky[row]), cells(bare, open[row]));
                        sky[row] &= !(met << foot.x);
                        open[row] &= !(land << foot.x);
                        while met != 0 {
                            let x = met.trailing_zeros() as i32;
                            met &= met - 1;
                            let m = brick.get((x + BRICK * (y + BRICK * (row as i32 - foot.z))) as usize);
                            self.top[place(foot.x + x, row as i32)] = (cy * CHUNK + foot.y + y, m);
                        }
                        while land != 0 {
                            let x = land.trailing_zeros() as i32;
                            land &= land - 1;
                            self.ground[place(foot.x + x, row as i32)] = cy * CHUNK + foot.y + y;
                        }
                    }
                }
            }
            if open.iter().all(|&w| w == 0) {
                break;
            }
        }
    }
}

/// How high the land and what is on it goes in the columns of bricks, looked
/// at from `from` and once for every column of chunks.
struct Heights<'a> {
    world: &'a World,
    from: i32,
    known: FastMap<(i32, i32), [Option<i32>; (BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize]>,
}

impl<'a> Heights<'a> {
    fn new(world: &'a World, from: i32) -> Self {
        Self { world, from, known: FastMap::default() }
    }

    /// In the column of bricks at (`x`, `z`) (bricks), cells.
    fn at(&mut self, x: i32, z: i32) -> Option<i32> {
        const N: i32 = BRICKS_PER_AXIS;
        let (c, i) = ((x.div_euclid(N), z.div_euclid(N)), x.rem_euclid(N) + N * z.rem_euclid(N));
        let tops = self.known.entry(c).or_insert_with(|| {
            let mut tops = [None; (N * N) as usize];
            for (cy, chunk) in chunks_down(self.world, c.0, c.1, self.from) {
                for (i, top) in (0..N * N).zip(&mut tops).filter(|(_, top)| top.is_none()) {
                    let slot = |y: i32| (i % N + N * (y + N * (i / N))) as usize;
                    *top = (0..N).rev().find(|&y| chunk.brick(slot(y)).solid_count() >= 32).map(|y| (cy * N + y + 1) * BRICK);
                }
                if tops.iter().all(Option::is_some) {
                    break;
                }
            }
            tops
        });
        tops[i as usize]
    }
}

/// Snow on the column of chunks `c`: where the wind lets it lie as it falls
/// it was so many cells deep and will be so many. `beside`: which of those
/// next to it (at -x, x, -z and z) will get the same.
fn lay_snow(heights: &mut Heights, c: IVec3, beside: [bool; 4], wind: Vec3, (was, will): (f32, f32), patches: &mut Vec<Patch>) {
    let world = heights.world;
    let tops = Tops::of(world, c.x, c.z, heights.from);
    // the wind takes it off what stands out and leaves it in the lee
    let n = BRICKS_PER_AXIS;
    let blows = (wind.length() / 12.0).min(1.0);
    let upwind = wind.try_normalize().unwrap_or(Vec3::ZERO) * -1.0;
    // (for a brick more on every side: the next column goes on from there)
    const M: usize = BRICKS_PER_AXIS as usize + 2;
    let drift: [f32; M * M] = std::array::from_fn(|i| {
        let b = IVec3::new(c.x * n + (i % M) as i32 - 1, 0, c.z * n + (i / M) as i32 - 1);
        let Some(own) = heights.at(b.x, b.z).filter(|_| blows > 0.1) else { return 1.0 };
        let mut over = |d: f32| {
            let q = b + (upwind * d).round().as_ivec3();
            heights.at(q.x, q.z).map_or(0.0, |t| (t - own) as f32 * VOXEL_M)
        };
        let wall = over(4.0).max(over(9.0) * 0.8).max(over(16.0) * 0.5).clamp(0.0, 1.0);
        let edge = (-over(-5.0)).min(-over(5.0)).clamp(0.0, 1.0);
        1.0 + blows * (0.9 * wall - 0.6 * edge)
    });
    // between the columns of bricks it goes over smoothly
    let near: [(usize, f32); WIDE] = std::array::from_fn(|v| {
        let at = (v as f32 - 0.5) / BRICK as f32 + 0.5;
        (at.floor() as usize, at.fract())
    });
    let (mut broad, mut fine) = (NoiseWalk::new(0x5A0), NoiseWalk::new(0x5A1));
    // How high it would lie if it held to itself on any slope, one cell round
    // the column too.
    const FREE: i32 = i32::MAX / 2;
    let end = WIDE - 1;
    let mut to = [FREE; WIDE * WIDE];
    for (i, to) in to.iter_mut().enumerate() {
        let (x, z) = (i % WIDE, i / WIDE);
        let ground = tops.ground[i];
        if ground == NONE_THERE || (x == 0 || x == end) && (z == 0 || z == end) {
            continue;
        }
        *to = ground;
        let m = tops.top[i].1;
        let gets = [x == 0, x == end, z == 0, z == end].into_iter().zip(beside).all(|(there, gets)| !there || gets);
        if !gets || is_water(m) || is_foliage(m) || m == ids::EMBER {
            continue;
        }
        let ((u, fu), (v, fv)) = (near[x], near[z]);
        let at = |u: usize, v: usize| drift[u + M * v];
        let much = (at(u, v) * (1.0 - fu) + at(u + 1, v) * fu) * (1.0 - fv) + (at(u, v + 1) * (1.0 - fu) + at(u + 1, v + 1) * fu) * fv;
        let (gx, gz) = ((c.x * CHUNK + x as i32 - 1) as f32, (c.z * CHUNK + z as i32 - 1) as f32);
        let rough = broad.at(gx / 23.0, gz / 23.0) * 1.6 + fine.at(gx / 5.0, gz / 5.0) * 0.6;
        let before = if was > 0.0 { (was * much + rough).floor() as i32 } else { 0 };
        *to += ((will * much + rough).floor() as i32 - before).max(0);
    }
    // and no higher than it stands over what is beside it (which is the ground
    // where there is none: a slope begins at the edge of a roof and not at the
    // foot of the wall)
    let mut held = true;
    while std::mem::take(&mut held) {
        let mut most = |to: &mut [i32], i: usize, beside: [i32; 2]| {
            let most = to[i].min(beside[0].min(beside[1]).saturating_add(SNOW_STANDS)).max(tops.ground[i]);
            held |= most < to[i];
            to[i] = most;
        };
        for i in 0..WIDE * WIDE {
            let left = if i % WIDE > 0 { to[i - 1] } else { FREE };
            let back = if i >= WIDE { to[i - WIDE] } else { FREE };
            most(&mut to, i, [left, back]);
        }
        for i in (0..WIDE * WIDE).rev() {
            let right = if i % WIDE < end { to[i + 1] } else { FREE };
            let front = if i < WIDE * end { to[i + WIDE] } else { FREE };
            most(&mut to, i, [right, front]);
        }
    }
    for i in 0..n * n {
        let foot = IVec3::new(i % n, 0, i / n) * BRICK;
        // from where up to where there is some of it in each column of cells
        let mut layers = [(0, 0); (BRICK * BRICK) as usize];
        for (k, layer) in (0..).zip(&mut layers) {
            let i = (foot.x + k % BRICK) as usize + 1 + WIDE * ((foot.z + k / BRICK) as usize + 1);
            let ground = tops.ground[i];
            if ground != NONE_THERE {
                *layer = (ground + 1, to[i].max(ground) + 1);
            }
        }
        let some = layers.iter().filter(|l| l.1 > l.0);
        let Some((lo, hi)) = some.copied().reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))) else { continue };
        for by in lo.div_euclid(BRICK)..=(hi - 1).div_euclid(BRICK) {
            let mut cells = NONE;
            for (k, &(from, to)) in layers.iter().enumerate() {
                let (from, to) = ((from - by * BRICK).clamp(0, BRICK), (to - by * BRICK).clamp(0, BRICK));
                if to > from {
                    let column = 0x0101_0101_0101_0101u64 >> (8 * (BRICK - (to - from))) << (8 * from);
                    cells[k / BRICK as usize] |= column << (k % BRICK as usize);
                }
            }
            let brick = IVec3::new(c.x * n + i % n, by, c.z * n + i / n);
            let free = world.brick(brick).map_or(ALL, |b| bits::less(&ALL, &b.bits_where(&|m| m != AIR)));
            let cells = bits::and(&cells, &free);
            if bits::any(&cells) && world.is_loaded(brick * BRICK) {
                patches.push(Patch { brick, cells, material: ids::SNOW });
            }
        }
    }
}

/// The cell that stands out most round `at`, `reach` metres each way: height
/// counts, and being near.
fn highest(world: &World, at: IVec3, reach: f32) -> Option<IVec3> {
    let r = (reach / VOXEL_M) as i32 / CHUNK;
    let c = at.div_euclid(IVec3::splat(CHUNK));
    let score = |d: IVec3, y: i32| (y - at.y) as f32 - 0.8 * (d * CHUNK).as_vec3().length();
    // the columns of chunks by what they can have at best
    let rows: Vec<i32> = (-r..=r).collect();
    let row = |&z: &i32| {
        let tops = (-r..=r).filter_map(|x| Some((IVec3::new(x, 0, z), chunks_down(world, c.x + x, c.z + z, at.y).next()?.0)));
        tops.map(|(d, cy)| (score(d, (cy + 1) * CHUNK), d)).collect::<Vec<_>>()
    };
    let mut columns = crate::crew::share(&rows, row).concat();
    columns.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best: Option<(f32, IVec3)> = None;
    for (at_best, d) in columns {
        if best.is_some_and(|b| at_best <= b.0) {
            break;
        }
        let tops = Tops::of(world, c.x + d.x, c.z + d.z, at.y);
        for (z, x) in (0..CHUNK).flat_map(|z| (0..CHUNK).map(move |x| (z, x))) {
            let (y, m) = tops.top[x as usize + 1 + WIDE * (z as usize + 1)];
            if y != NONE_THERE && !is_water(m) && best.is_none_or(|b| score(d, y) > b.0) {
                best = Some((score(d, y), IVec3::new((c.x + d.x) * CHUNK + x, y, (c.z + d.z) * CHUNK + z)));
            }
        }
    }
    best.map(|b| b.1)
}

/// Is `p` metal that goes on down into the ground?
fn leads_down(world: &World, p: IVec3) -> bool {
    // (what gives before it breaks is a metal)
    let strengths = crate::material::strengths();
    let metal = |m: MaterialId| strengths[m as usize].is_some_and(|s| s.ductile);
    let earth = |m: MaterialId| matches!(m, ids::DIRT | ids::GRASS | ids::SAND | ids::GRAVEL | ids::STONE);
    if !metal(world.material(p)) {
        return false;
    }
    let holds = |b: IVec3, test: &dyn Fn(MaterialId) -> bool| world.brick(b).is_some_and(|k| bits::any(&k.bits_where(test)));
    let first = p.div_euclid(IVec3::splat(BRICK));
    let mut seen: crate::fasthash::FastSet<IVec3> = std::iter::once(first).collect();
    let mut open = vec![first];
    while let Some(b) = open.pop() {
        if holds(b, &earth) || holds(b - IVec3::Y, &earth) {
            return true;
        }
        for d in (0..27).map(|i| IVec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1)) {
            if seen.len() < 40_000 && holds(b + d, &metal) && seen.insert(b + d) {
                open.push(b + d);
            }
        }
    }
    false
}

/// The highest wood `gap` cells or more below `p`, down to a metre further,
/// and within a metre of the line down from it: the nearest of its layer.
fn wood_below(world: &World, p: IVec3, gap: i32) -> Option<IVec3> {
    let r = (1.0 / VOXEL_M) as i32;
    let (top, foot) = (p.y - gap, p.y - gap - r);
    let wood = |m: MaterialId| crate::material::fracture(m) == crate::material::Fracture::Splinter;
    let brick = |c: i32| c.div_euclid(BRICK);
    (brick(foot)..=brick(top)).rev().find_map(|by| {
        let square = (brick(p.z - r)..=brick(p.z + r)).flat_map(|bz| (brick(p.x - r)..=brick(p.x + r)).map(move |bx| IVec3::new(bx, by, bz)));
        let found: Vec<(IVec3, Bits)> = square.filter_map(|b| Some((b, world.brick(b)?.bits_where(&wood)))).filter(|(_, bits)| *bits != NONE).collect();
        let layer = |y: i32| {
            let cells = found.iter().flat_map(|(b, bits)| {
                (0..BRICK * BRICK)
                    .filter(move |i| bits[(i / BRICK) as usize] >> (i % BRICK + (y - b.y * BRICK) * BRICK) & 1 != 0)
                    .map(move |i| IVec3::new(b.x * BRICK + i % BRICK, y, b.z * BRICK + i / BRICK))
            });
            let off = |q: &IVec3| (q.x - p.x).pow(2) + (q.z - p.z).pow(2);
            cells.filter(|q| off(q) <= r * r).min_by_key(|q| (off(q), q.z, q.x))
        };
        if found.is_empty() {
            None
        } else {
            (foot.max(by * BRICK)..=top.min(by * BRICK + BRICK - 1)).rev().find_map(layer)
        }
    })
}

/// Cut the slope round `at` into clods: what they are of, and which way is
/// down.
fn slide(world: &World, at: IVec3, radius: f32, depth: f32, snow: bool, seed: u32) -> (Vec<CellSet>, Vec3) {
    let earth = move |m: MaterialId| {
        if snow {
            m == ids::SNOW
        } else {
            matches!(m, ids::DIRT | ids::GRASS | ids::SAND | ids::GRAVEL | ids::MOSS | ids::PATH | ids::STONE | ids::SNOW)
        }
    };
    let r = radius / VOXEL_M;
    let height = |x: f32, z: f32| {
        let top = at + IVec3::new(x as i32, r as i32, z as i32);
        (0..2 * r as i32).map(|k| top - IVec3::Y * k).find(|&p| earth(world.material(p))).map(|p| p.y as f32)
    };
    // the plane that lies best on the slope
    let mut points = vec![];
    for ring in [0.0, 0.35, 0.7, 0.95] {
        for k in 0..if ring == 0.0 { 1 } else { 16 } {
            let turn = k as f32 / 16.0 * std::f32::consts::TAU;
            let (x, z) = (turn.cos() * ring * r, turn.sin() * ring * r);
            points.extend(height(x, z).map(|y| Vec3::new(x, y, z)));
        }
    }
    if points.is_empty() {
        return (vec![], Vec3::ZERO);
    }
    let mean = points.iter().sum::<Vec3>() / points.len() as f32;
    let (mut xx, mut zz, mut xz, mut xy, mut zy) = (1e-3, 1e-3, 0.0, 0.0, 0.0);
    for p in points.iter().map(|p| *p - mean) {
        (xx, zz, xz, xy, zy) = (xx + p.x * p.x, zz + p.z * p.z, xz + p.x * p.z, xy + p.x * p.y, zy + p.z * p.y);
    }
    let det = xx * zz - xz * xz;
    let (sx, sz) = ((xy * zz - zy * xz) / det, (zy * xx - xy * xz) / det);
    let flat = Vec3::new(-sx, 0.0, -sz).try_normalize().unwrap_or(Vec3::X);
    let down = Vec3::new(flat.x, sx * flat.x + sz * flat.z, flat.z).normalize();
    // It slips on a smooth bed under the plane: a bowl above, that begins
    // with a scarp, and below the middle a chute that comes up to the surface
    // so gently that it still leads down. (In a bowl with a rim all round it
    // would only settle.)
    let steep = (sx * sx + sz * sz).sqrt().max(0.05);
    let long = (depth / radius / (0.55 * steep)).clamp(1.0, 1.5);
    let bed = |x: f32, z: f32| {
        let (s, t) = ((x * flat.x + z * flat.z) / r, (z * flat.x - x * flat.z) / r);
        let deep = if s < 0.0 { (1.0 - s * s - t * t).max(0.0).sqrt() } else { (1.0 - t * t).max(0.0).sqrt() - s / long };
        (deep > 0.0).then(|| mean.y + sx * (x - mean.x) + sz * (z - mean.z) - depth / VOXEL_M * deep)
    };
    let volume = radius * radius * depth * (1.05 + 0.67 * long);
    let size = (volume / CLODS).cbrt().max(CLOD_M) / VOXEL_M;
    let site = |g: IVec3| {
        let h = hash2(hash2(seed, g.x, g.y), g.z, 0xC10D);
        (g.as_vec3() + Vec3::new(unit(h), unit(h.wrapping_mul(0x9E37_79B1)), unit(h.wrapping_mul(0x85EB_CA6B)))) * size
    };
    let br = (r * long / BRICK as f32).ceil() as i32;
    let mid = at.div_euclid(IVec3::splat(BRICK));
    let columns: Vec<(i32, i32)> = (-br..=br).flat_map(|z| (-br..=br).map(move |x| (mid.x + x, mid.z + z))).collect();
    type Sites = crate::fasthash::FastSet<[i32; 3]>;
    let cut = |&(bx, bz): &(i32, i32), slivers: &Sites| {
        let mut out: Vec<(IVec3, IVec3, Bits)> = vec![];
        for by in (mid.y - br - 1..=mid.y + br + 1).rev() {
            let b = IVec3::new(bx, by, bz);
            let Some(brick) = world.brick(b) else { continue };
            let mut own = brick.bits_where(&earth);
            if !bits::any(&own) {
                continue;
            }
            for z in 0..BRICK {
                for x in 0..BRICK {
                    let p = b * BRICK + IVec3::new(x, 0, z);
                    let from = bed((p.x - at.x) as f32 + 0.5, (p.z - at.z) as f32 + 0.5).map_or(BRICK, |y| (y.ceil() as i32 - p.y).clamp(0, BRICK));
                    for y in 0..from {
                        own[z as usize] &= !(1 << (x + BRICK * y));
                    }
                }
            }
            if !bits::any(&own) {
                continue;
            }
            // the clods that come near this brick
            let middle = ((b * BRICK).as_vec3() + 0.5 * BRICK as f32) - at.as_vec3();
            let g = (middle / size).floor().as_ivec3();
            let round = (0..125).map(|i| g + IVec3::new(i % 5 - 2, i / 5 % 5 - 2, i / 25 - 2)).filter(|g| !slivers.contains(&g.to_array()));
            let mut near: Vec<(f32, IVec3, Vec3)> = round.map(|g| (site(g), g)).map(|(s, g)| (s.distance(middle), g, s)).collect();
            if near.is_empty() {
                continue;
            }
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            let reach = near[0].0 + 3f32.sqrt() * BRICK as f32;
            near.retain(|n| n.0 <= reach);
            if near.len() == 1 {
                out.push((near[0].1, b, own));
                continue;
            }
            let mut of = vec![NONE; near.len()];
            for c in bits::cells(own) {
                let p = (b * BRICK + c).as_vec3() + 0.5 - at.as_vec3();
                let k = (0..near.len()).min_by(|&i, &j| near[i].2.distance_squared(p).total_cmp(&near[j].2.distance_squared(p))).expect("one is nearest");
                of[k][c.z as usize] |= 1 << (c.x + BRICK * c.y);
            }
            out.extend(near.iter().zip(of).filter(|(_, m)| bits::any(m)).map(|(n, m)| (n.1, b, m)));
        }
        out
    };
    let all =
        |slivers: &Sites| crate::crew::share(&columns.chunks(64).collect::<Vec<_>>(), |some| some.iter().flat_map(|c| cut(c, slivers)).collect::<Vec<_>>());
    // what the bowl leaves of some clods is too little for one
    let mut sizes: std::collections::BTreeMap<[i32; 3], usize> = Default::default();
    for (g, _, cells) in all(&Sites::default()).into_iter().flatten() {
        *sizes.entry(g.to_array()).or_default() += bits::count(&cells);
    }
    let slivers: Sites = sizes.iter().filter(|s| (*s.1 as f32) < SLIVER * size.powi(3)).map(|s| *s.0).collect();
    let mut clods: std::collections::BTreeMap<[i32; 3], CellSet> = Default::default();
    for (g, b, cells) in all(&slivers).into_iter().flatten() {
        clods.entry(g.to_array()).or_default().add(b, &cells);
    }
    (clods.into_values().collect(), down)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The next wood down a leaning trunk is the highest there is, and of
    /// that the nearest; past the foot of the tree there is none.
    #[test]
    fn a_strip_goes_down_the_trunk() {
        let mut world = World::with_chunks(IVec3::splat(8));
        // a trunk that leans a cell in four, a stone beside it, and a stake
        for y in 40..200 {
            world.fill_box(IVec3::new(100 + y / 4, y, 100), IVec3::new(108 + y / 4, y + 1, 108), ids::LOG);
        }
        world.fill_box(IVec3::new(110, 0, 110), IVec3::new(118, 200, 118), ids::STONE);
        world.fill_box(IVec3::new(100, 20, 60), IVec3::new(104, 90, 64), ids::LOG);
        let top = IVec3::new(150, 199, 104);
        let gap = (1.1 / VOXEL_M).ceil() as i32;
        let next = wood_below(&world, top, gap).expect("the trunk goes on");
        assert_eq!(next, IVec3::new(107 + (199 - gap) / 4, 199 - gap, 104));
        // under the foot of the trunk only the stake is left
        let last = wood_below(&world, IVec3::new(110, 39 + gap, 100), gap).expect("the stake is near");
        assert_eq!(last, IVec3::new(103, 39, 63));
        assert_eq!(wood_below(&world, IVec3::new(110, 19 + gap, 100), gap), None);
        assert_eq!(wood_below(&world, IVec3::new(110, 39 + gap, 100 + (1.0 / VOXEL_M) as i32), gap), None, "the stake is too far off");
    }
}
