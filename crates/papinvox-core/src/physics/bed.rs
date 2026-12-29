//! What lies in a heap is ground to what moves on it.
//!
//! The solver goes over all that is awake at every step, and what touches
//! something that is awake is awake itself. One chip that rocks on top of a
//! house that came down kept all of it going, hundreds of pieces of which none
//! went anywhere. So a piece that has lain in its place for a while, on the
//! ground or on others that do, is bedded: to the solver it is ground.
//!
//! It is loose again before anything could move it. What comes at it is seen
//! ahead; what creeps up to it and pushes, or weighs on an end of it that
//! nothing is under, is felt at the end of a step, and only what is enough to
//! move it counts: a chip that is caught under a wall does not stir the wall.
//! The water, the wind, a hand, a cut or a hole beside it stir it themselves,
//! and so does ground that shakes harder than it holds, or harder than it is known
//! to bear: a house that rests on its broken foot does not slide, but it may
//! come down on it, and nobody asks ground about that. And as it lies only for as
//! long as what it lies on does, it is loose as soon as one of those is, with
//! all that lies on it in turn: ground weighs on nothing, and what goes from
//! under it without a push would leave it in the air.
//! All of that is told by where the bodies are and how they move, so that a
//! world that is loaded goes on like the one that was saved.
use super::{mirror_bounds_at, Flow, Handle, Physics, FRICTION, GRAVITY_MS2};
use crate::VOXEL_M;
use glam::{Vec3, Vec3Swizzles};
use rapier3d::prelude::{PhysicsWorld, RigidBodyHandle, RigidBodyType};
use std::collections::{BTreeMap, BTreeSet};

/// Ticks after which a piece that has not got away from its place beds in,
/// and every how many of them it is looked for some.
const LAIN: u32 = crate::sim::TICK_HZ / 2;
const LOOKS: u64 = 10;
/// What was stirred and does not go anywhere either beds in again after this
/// much less.
pub(crate) const STIRRED: u32 = LAIN - 10;
/// What got away from its place no longer ago than this is on its way.
const GOING: u32 = LAIN / 2;
/// What comes this fast, metres a second, is met by a loose body and not by
/// ground; what is slower has to push.
const COMES_MS: f32 = 0.5;
/// What a blow would get going slower than this stays: friction stops it
/// within a millimetre.
const GETS_MS: f32 = 0.1;
/// So near to one another two bodies may touch in the next step, metres.
const NEAR_M: f32 = 0.025;
/// A piece beds in if it would lie as well with so many times less weight
/// against what the loose ones do to it: it is not to be loose again for the
/// next bit of a push.
const SPARE: f32 = 2.0;
/// Nor does it while the loose ones bear this share of its weight: they may go.
const CARRIED: f32 = 0.3;
/// The part of a push that goes up in what holds something up.
const UNDER: f32 = 0.3;
/// A piece that leans on others may go when the ground shakes this hard, to
/// its weight.
const LEANS: f32 = 0.05;

/// A box round a body, metres.
type Place = (Vec3, Vec3, u64);

/// How far what is under a piece reaches out from below its middle, metres,
/// in each of eight directions. Nothing where it does not reach the middle.
pub(crate) type Foot = [f32; 8];

/// A piece is ground to the others: until the ground shakes with more than
/// `holds` of its weight, or something lifts it from its `foot`, and while the
/// pieces it lies `on` are ground too.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Bed {
    pub holds: f32,
    pub foot: Foot,
    pub on: Vec<u64>,
}

/// A contact of a piece that may bed in: what it is with (None: the ground),
/// is that ground or as good, which way does it push the piece and how hard,
/// N s, and where, from its middle.
struct Rest {
    on: Option<u64>,
    firm: bool,
    normal: Vec3,
    push: f32,
    at: Vec3,
}

/// Make body `was` ground to the solver: from now on it is the body that is
/// returned.
///
/// One that is only told to be fixed keeps its place in the solver's list of
/// all that is awake, for that is left by falling asleep and ground never does.
/// It would be gone over at every step. And what is jointed is solved in more
/// steps than the rest, with all that touches it, which such a piece is not
/// counted to: a floor that lies on three of them and on three columns that
/// something hangs on was let down on the one side for all of its own steps,
/// and only then told that there is ground. So the colliders go over to a body
/// that was ground from the beginning.
pub(super) fn ground(pw: &mut PhysicsWorld, was: RigidBodyHandle) -> Option<RigidBodyHandle> {
    let mut rb = pw.bodies.get(was)?.clone();
    rb.set_body_type(RigidBodyType::Fixed, false);
    rb.sleep();
    let colliders = rb.colliders().to_vec();
    let now = pw.bodies.insert(rb);
    for c in colliders {
        pw.colliders.set_parent(c, Some(now), &mut pw.bodies);
    }
    pw.remove_body(was);
    // (each of them has added its mass to that of all)
    pw.bodies[now].recompute_mass_properties_from_colliders(&pw.colliders);
    Some(now)
}

impl Handle {
    pub(super) fn place(&self, rb: &rapier3d::prelude::RigidBody) -> (Vec3, Vec3) {
        let pose = rb.position();
        let (lo, hi) = mirror_bounds_at(pose.translation / VOXEL_M, pose.rotation, &self.bounds);
        (lo * VOXEL_M, hi * VOXEL_M)
    }
}

impl Physics {
    /// Body `id` is pushed or loses its hold: it is loose, and so is all that
    /// lies on it.
    pub(super) fn stir(&mut self, id: u64) {
        let mut up = vec![id];
        while let Some(id) = up.pop() {
            let Some(h) = self.handles.get_mut(&id) else { continue };
            if h.bedded.take().is_none() {
                continue;
            }
            h.lain = STIRRED;
            if let Some(rb) = self.pw.bodies.get_mut(h.rb) {
                rb.set_body_type(RigidBodyType::Dynamic, true);
            }
            let on_it = |h: &Handle| h.bedded.as_ref().is_some_and(|b| b.on.contains(&id));
            up.extend(self.handles.iter().filter(|(_, h)| on_it(h)).map(|(&id, _)| id));
        }
    }

    /// Body `id` is ground until it is stirred.
    pub(super) fn bed(&mut self, id: u64, bed: Bed) {
        let Some(h) = self.handles.get_mut(&id) else { return };
        let Some(rb) = ground(&mut self.pw, h.rb) else { return };
        (h.rb, h.bedded) = (rb, Some(bed));
    }

    /// Something was where these boxes are, metres, and is not any more, or not
    /// all of it: what lay there is loose.
    pub(super) fn stir_beside(&mut self, boxes: &[(Vec3, Vec3)]) {
        if boxes.is_empty() {
            return;
        }
        let beds = self.beds();
        let beside = boxes.iter().flat_map(|&(lo, hi)| beds.reach(lo - NEAR_M, hi + NEAR_M));
        let up: BTreeSet<u64> = beside.collect();
        up.into_iter().for_each(|id| self.stir(id));
    }

    /// How hard the ground shakes to the sides, to what things weigh on it.
    fn shaken(&self) -> f32 {
        let g = self.pw.gravity;
        g.with_y(0.0).length() / (-g.y).max(0.05 * GRAVITY_MS2)
    }

    /// May body `id` be left to itself when the ground shakes so hard?
    fn bears(&self, id: u64, shaken: f32) -> bool {
        self.frail.binary_search_by_key(&id, |f| f.0).map_or(true, |i| shaken <= self.frail[i].1)
    }

    fn beds(&self) -> Beds {
        self.places(|_, h| h.bedded.is_some())
    }

    /// Where the bodies are that `are` is for.
    fn places(&self, are: impl Fn(u64, &Handle) -> bool) -> Beds {
        let of = |(&id, h): (&u64, &Handle)| {
            let (lo, hi) = h.place(self.pw.bodies.get(h.rb)?);
            Some((lo, hi, id))
        };
        Beds::new(self.handles.iter().filter(|(&id, h)| are(id, h)).filter_map(of).collect())
    }

    /// Before a step: what is about to be hit, or shaken off, is loose.
    pub(super) fn stir_ahead(&mut self) {
        if self.handles.values().all(|h| h.bedded.is_none()) {
            return;
        }
        let shaken = self.shaken();
        let goes = |(&id, h): &(&u64, &Handle)| h.bedded.as_ref().is_some_and(|b| shaken > b.holds || !self.bears(id, shaken));
        let mut up: BTreeSet<u64> = self.handles.iter().filter(goes).map(|(&id, _)| id).collect();
        let dt = self.pw.integration_parameters.dt;
        // how fast it is, and how much of that is that it turns
        let comes = |(&id, h): (&u64, &Handle)| {
            let rb = self.pw.bodies.get(h.rb).filter(|rb| h.bedded.is_none() && !rb.is_sleeping())?;
            let turns = h.bounds.radius(rb.local_center_of_mass() / VOXEL_M) * VOXEL_M * rb.angvel().length();
            let fast = rb.linvel().length() + turns;
            (fast > COMES_MS).then_some((id, (fast, turns)))
        };
        let coming: BTreeMap<u64, (f32, f32)> = self.handles.iter().filter_map(comes).collect();
        if !coming.is_empty() {
            // (a blow goes through what lies there loose, or sleeps, to what is
            // ground behind it)
            let still = self.places(|id, _| !coming.contains_key(&id));
            for (id, &(fast, turns)) in &coming {
                let h = &self.handles[id];
                let rb = &self.pw.bodies[h.rb];
                let (lo, hi) = h.place(rb);
                let (to, far) = (rb.linvel() * dt, turns * dt + NEAR_M);
                let met = still.reach(lo + to.min(Vec3::ZERO) - far, hi + to.max(Vec3::ZERO) + far);
                self.strike(&still, met.collect(), rb.mass(), rb.linvel().normalize_or_zero(), fast, &mut up);
            }
        }
        up.into_iter().for_each(|id| self.stir(id));
    }

    /// What gets going, `up`, when something of `mass` strikes the pieces `met`
    /// at `fast` m/s: those, and what touches them on the far side, and so on,
    /// for as long as the blow is enough for all of them together. (One that
    /// was ground still would swallow it for all that lie before it.)
    fn strike(&self, still: &Beds, mut met: Vec<u64>, mass: f32, way: Vec3, fast: f32, up: &mut BTreeSet<u64>) {
        let (push, mut all, mut k) = (mass * fast, mass, 0);
        while let Some(&id) = met.get(k) {
            k += 1;
            let Some((h, rb)) = self.handles.get(&id).and_then(|h| Some((h, self.pw.bodies.get(h.rb)?))) else { continue };
            if push < GETS_MS * (all + rb.mass()) {
                continue;
            }
            all += rb.mass();
            up.insert(id);
            let (lo, hi) = h.place(rb);
            let more: Vec<u64> = still.beyond(lo, hi, way).filter(|id| !met.contains(id)).collect();
            met.extend(more);
        }
    }

    /// What gives way, `up`, when `id` is pushed with `push` newtons: it and all
    /// that is before it, or nothing where those hold together.
    fn shove(&self, beds: &Beds, id: u64, push: Vec3, up: &mut BTreeSet<u64>) {
        let (hard, way) = (push.with_y(0.0).length(), push.with_y(0.0).normalize_or_zero());
        let holds = |id: u64| self.handles.get(&id).and_then(|h| h.bedded.as_ref()).map_or(0.0, |b| b.holds);
        // (what pushes it down as well makes it hold more)
        let (mut met, mut hold, mut k) = (vec![id], -push.y * holds(id), 0);
        while let Some(&id) = met.get(k) {
            k += 1;
            let Some((h, rb)) = self.handles.get(&id).and_then(|h| Some((h, self.pw.bodies.get(h.rb)?))) else { continue };
            hold += holds(id) * rb.mass() * GRAVITY_MS2;
            if hard <= hold {
                return;
            }
            let (lo, hi) = h.place(rb);
            let more: Vec<u64> = beds.beyond(lo, hi, way).filter(|id| !met.contains(id)).collect();
            met.extend(more);
        }
        up.extend(met);
    }

    /// After a step of `dt`: what something that goes pushes harder than it
    /// holds, or lifts or tips, is loose, and what has lain long enough beds in.
    pub(super) fn tend_beds(&mut self, falling: &[(u64, f32, u64)], dt: f32) {
        let some = self.handles.values().any(|h| h.bedded.is_some());
        let mut up = BTreeSet::new();
        let mut pushed: BTreeMap<u64, Vec3> = BTreeMap::new();
        let mut loads: BTreeMap<u64, Vec<(f32, Vec3)>> = BTreeMap::new();
        for (&id, h) in self.handles.iter().filter(|(_, h)| some && h.bedded.is_none() && self.goes(h)) {
            let Some(rb) = self.pw.bodies.get(h.rb) else { continue };
            let (way, com) = (rb.linvel(), rb.center_of_mass());
            for r in self.rests(id, h, |o| o.is_some_and(|o| o.bedded.is_some())) {
                let Some(on) = r.on else { continue };
                loads.entry(on).or_default().push((-r.normal.y * r.push / dt, com + r.at));
                // (one that slides drags it along)
                *pushed.entry(on).or_default() += (way.clamp_length_max(1.0) * FRICTION - r.normal) * r.push / dt;
            }
        }
        for (id, mut loads) in loads {
            let Some((h, rb)) = self.handles.get(&id).and_then(|h| Some((h, self.pw.bodies.get(h.rb)?))) else { continue };
            loads.iter_mut().for_each(|l| l.1 -= rb.center_of_mass());
            if h.bedded.as_ref().is_some_and(|b| lifted(&b.foot, self.weighs(h), &loads)) {
                up.insert(id);
            }
        }
        if !pushed.is_empty() {
            let beds = self.beds();
            for (id, push) in pushed {
                self.shove(&beds, id, push, &mut up);
            }
        }
        up.into_iter().for_each(|id| self.stir(id));
        if self.clock.is_multiple_of(LOOKS) {
            self.bed_down(falling, dt);
        }
    }

    /// Is it on its way, or may be at any moment? A piece that only leans there
    /// does not move another, however hard it presses: the others hold that as
    /// well, and all of them lie.
    fn goes(&self, h: &Handle) -> bool {
        h.jointed || h.lain < GOING || self.controls.iter().any(|c| c.0 == h.rb)
    }

    /// Newtons.
    fn weighs(&self, h: &Handle) -> f32 {
        self.pw.bodies.get(h.rb).map_or(0.0, |rb| rb.mass() * GRAVITY_MS2)
    }

    /// The contacts of body `id` with those that `with` is for (None: the
    /// ground).
    fn rests(&self, id: u64, h: &Handle, with: impl Fn(Option<&Handle>) -> bool) -> Vec<Rest> {
        let mut out = vec![];
        let Some(rb) = self.pw.bodies.get(h.rb).filter(|rb| !rb.is_sleeping()) else { return out };
        let com = rb.center_of_mass();
        for &col in rb.colliders() {
            for pair in self.pw.narrow_phase.contact_pairs_with(col) {
                if !pair.has_any_active_contact() {
                    continue;
                }
                let first = pair.collider1 == col;
                let there = if first { pair.collider2 } else { pair.collider1 };
                let (Some(own), Some(there)) = (self.pw.colliders.get(col), self.pw.colliders.get(there)) else { continue };
                let on = there.parent().and_then(|p| self.pw.bodies.get(p)).map(|b| b.user_data as u64);
                let other = on.and_then(|on| self.handles.get(&on));
                if on == Some(id) || !with(other) {
                    continue;
                }
                let (on, firm) = (on.filter(|_| other.is_some()), other.is_none_or(|o| o.bedded.is_some()));
                for m in pair.solver_manifolds() {
                    let normal = m.data.normal * if first { -1.0 } else { 1.0 };
                    let sub = if first { m.subshape_pos1() } else { m.subshape_pos2() };
                    for p in m.points.iter().filter(|p| p.data.impulse > 0.0) {
                        let local = if first { p.local_p1 } else { p.local_p2 };
                        let at = own.position() * sub.map_or(local, |s| *s * local);
                        out.push(Rest { on, firm, normal, push: p.data.impulse, at: at - com });
                    }
                }
            }
        }
        out
    }

    fn bed_down(&mut self, falling: &[(u64, f32, u64)], dt: f32) {
        let shaken = 1.3 * self.shaken();
        let may = |id: &u64, h: &Handle| {
            let free = h.bedded.is_none() && h.lain >= LAIN && !self.goes(h) && !self.mechanisms.contains_key(id) && h.flow == Flow::No;
            free && self.bears(*id, shaken) && h.last.submerged == 0.0 && falling.iter().all(|f| f.0 != *id)
        };
        let mut some: BTreeMap<u64, Vec<Rest>> = self.handles.iter().filter(|(id, h)| may(id, h)).map(|(&id, h)| (id, self.rests(id, h, |_| true))).collect();
        some.retain(|_, rests| !rests.is_empty());
        let need = shaken.max(LEANS * 0.9);
        // what leans on something that may still go stays with it, and so does
        // what leans on that
        loop {
            let mut held: BTreeSet<u64> = some.iter().filter(|(_, rests)| rests.iter().any(|r| r.firm && r.normal.y > UNDER)).map(|(&id, _)| id).collect();
            loop {
                let on_those = |rests: &Vec<Rest>| rests.iter().any(|r| r.normal.y > UNDER && r.on.is_some_and(|on| held.contains(&on)));
                let more: Vec<u64> = some.iter().filter(|(id, rests)| !held.contains(id) && on_those(rests)).map(|(&id, _)| id).collect();
                if more.is_empty() {
                    break;
                }
                held.extend(more);
            }
            let bed = |id: &u64, rests: &Vec<Rest>| {
                let goes = |on: u64| !held.contains(&on) && self.handles.get(&on).is_none_or(|h| self.goes(h));
                let loads: Vec<(f32, Vec3)> = rests.iter().filter(|r| !r.firm && r.on.is_some_and(goes)).map(|r| (r.normal.y * r.push / dt, r.at)).collect();
                let weight = self.handles.get(id).map_or(0.0, |h| self.weighs(h));
                lying(rests, &held, need).filter(|bed| held.contains(id) && settled(&bed.foot, weight, &loads))
            };
            let going: Vec<u64> = some.iter().filter(|(id, rests)| bed(id, rests).is_none()).map(|(&id, _)| id).collect();
            if going.is_empty() {
                let beds: Vec<(u64, Bed)> = some.iter().filter_map(|(id, rests)| Some((*id, bed(id, rests)?))).collect();
                beds.into_iter().for_each(|(id, bed)| self.bed(id, bed));
                return;
            }
            for id in going {
                some.remove(&id);
            }
        }
    }
}

/// How a piece lies on those of its `rests` that lie themselves, which `held`
/// do as well: on what is under it, and only if that does not do, on what it
/// leans on too. None if it does not hold more than `need` of its weight so.
fn lying(rests: &[Rest], held: &BTreeSet<u64>, need: f32) -> Option<Bed> {
    let firm = || rests.iter().filter(|r| r.normal.y >= -UNDER && (r.firm || r.on.is_some_and(|on| held.contains(&on))));
    let on = |rests: &mut dyn Iterator<Item = &Rest>| rests.filter_map(|r| r.on).collect::<BTreeSet<u64>>().into_iter().collect();
    let under = || firm().filter(|r| r.normal.y > UNDER);
    let foot = foot(under());
    let alone = holds(under());
    if alone > need {
        return Some(Bed { holds: alone, foot, on: on(&mut under()) });
    }
    let all = holds(firm());
    (all > need).then(|| Bed { holds: all, foot, on: on(&mut firm()) })
}

/// Which way is the `k`th direction of a [`Foot`], x and z?
fn way(k: usize) -> glam::Vec2 {
    glam::Vec2::from_angle(k as f32 * std::f32::consts::FRAC_PI_4)
}

fn foot<'a>(under: impl Iterator<Item = &'a Rest> + Clone) -> Foot {
    std::array::from_fn(|k| under.clone().map(|r| way(k).dot(r.at.xz())).fold(0.0, f32::max))
}

/// Do these `loads` take a piece of this `weight`, newtons, off its `foot`:
/// all of it, or the one side over the edge of the other? Each is how hard it
/// pushes up, or less than nothing for one that weighs on it, and where, from
/// the middle of the piece. (Over an edge that its middle is beyond it would
/// tip by itself: what it leans on holds it there.)
fn lifted(foot: &Foot, weight: f32, loads: &[(f32, Vec3)]) -> bool {
    let over = |k: usize| loads.iter().map(|(up, at)| up * (foot[k] - way(k).dot(at.xz()))).sum::<f32>();
    loads.iter().map(|l| l.0).sum::<f32>() > weight || (0..8).any(|k| foot[k] > 0.0 && over(k) > weight * foot[k])
}

/// May a piece bed in on its `foot` with what the loose ones do to it?
fn settled(foot: &Foot, weight: f32, loads: &[(f32, Vec3)]) -> bool {
    loads.iter().map(|l| l.0.max(0.0)).sum::<f32>() < CARRIED * weight && !lifted(foot, weight / SPARE, loads)
}

/// How hard the ground may shake to the sides, to the weight of what lies on
/// it, before that slides or tips over what holds it up: not at all where its
/// middle is over nothing and it leans on nothing either.
fn holds<'a>(rests: impl Iterator<Item = &'a Rest> + Clone) -> f32 {
    let under = || rests.clone().filter(|r| r.normal.y > UNDER);
    let low = -under().map(|r| r.at.y).sum::<f32>() / under().count().max(1) as f32;
    let out = foot(under()).into_iter().fold(f32::MAX, f32::min);
    let leans = rests.clone().any(|r| r.normal.y.abs() <= UNDER);
    (out / low.max(0.02)).clamp(if leans { LEANS } else { 0.0 }, FRICTION)
}

/// Where bodies are that lie still, in a row along x.
struct Beds {
    places: Vec<Place>,
    widest: f32,
}

impl Beds {
    fn new(mut places: Vec<Place>) -> Self {
        places.sort_by(|a, b| a.0.x.total_cmp(&b.0.x).then(a.2.cmp(&b.2)));
        let widest = places.iter().map(|p| p.1.x - p.0.x).fold(0.0, f32::max);
        Self { places, widest }
    }

    /// Those that reach into a box.
    fn places(&self, lo: Vec3, hi: Vec3) -> impl Iterator<Item = &Place> + '_ {
        let first = self.places.partition_point(|p| p.0.x < lo.x - self.widest);
        let row = self.places[first..].iter().take_while(move |p| p.0.x <= hi.x);
        row.filter(move |p| p.0.cmple(hi).all() && p.1.cmpge(lo).all())
    }

    fn reach(&self, lo: Vec3, hi: Vec3) -> impl Iterator<Item = u64> + '_ {
        self.places(lo, hi).map(|p| p.2)
    }

    /// Those that touch such a box and lie further on that `way`.
    fn beyond(&self, lo: Vec3, hi: Vec3, way: Vec3) -> impl Iterator<Item = u64> + '_ {
        let on = move |p: &&Place| {
            let off = p.0 + p.1 - lo - hi;
            off.dot(way) > 0.5 * off.length()
        };
        self.places(lo - NEAR_M, hi + NEAR_M).filter(on).map(|p| p.2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::VoxelBody;
    use crate::material::ids::{PLANKS, STONE};
    use crate::sim::{Command, Sim};
    use crate::world::{EditShape, World, AIR};
    use crate::{scene::dm, RES};
    use glam::IVec3;

    fn block(size: IVec3, m: u16) -> Vec<(IVec3, u16)> {
        (0..size.element_product()).map(|i| (IVec3::new(i % size.x, i / size.x % size.y, i / (size.x * size.y)), m)).collect()
    }

    /// A stone field, 0.4 m up.
    fn field() -> Sim {
        let mut w = World::with_chunks(dm(2, 2, 2));
        w.fill_box(IVec3::ZERO, dm(64, 4, 64), STONE);
        Sim::new(w)
    }

    fn put(s: &mut Sim, at: IVec3, size: IVec3, m: u16) -> u64 {
        let cells: Vec<_> = block(size, m).iter().map(|c| (c.0 + at, c.1)).collect();
        s.spawn_body(VoxelBody::from_world_cells(0, &cells))
    }

    fn of(s: &Sim, id: u64) -> &VoxelBody {
        s.bodies.iter().find(|b| b.id == id).expect("it is there")
    }

    fn step(s: &mut Sim, ticks: u32) {
        for _ in 0..ticks {
            s.step();
        }
    }

    /// A block of stone with one of planks on it, both bedded, and one beside
    /// them that is never left in peace, so that they are not just asleep.
    fn bedded() -> (Sim, [u64; 3]) {
        let mut s = field();
        let ids = [put(&mut s, dm(30, 4, 30), dm(6, 4, 6), STONE), put(&mut s, dm(31, 8, 31), dm(4, 3, 4), PLANKS)];
        let restless = put(&mut s, dm(36, 4, 32), dm(2, 2, 2), PLANKS);
        for _ in 0..150 {
            s.rigid.press(restless, Vec3::Y * 0.1, Vec3::ZERO);
            s.step();
        }
        assert!(!of(&s, restless).sleeping);
        for id in ids {
            assert!(of(&s, id).bedded.is_some() && of(&s, id).sleeping, "{id} is ground");
            let h = &s.rigid.handles[&id];
            assert!(s.rigid.pw.islands.active_bodies().all(|b| b != h.rb), "{id} is not gone over");
            let (is, was) = (s.rigid.weighs(h), of(&s, id).mass.mass_kg * GRAVITY_MS2);
            assert!((is / was - 1.0).abs() < 0.01, "{id} weighs {is} N, not {was}");
        }
        (s, [ids[0], ids[1], restless])
    }

    /// Metres that `id` gets from where it is in so many ticks.
    fn goes(s: &mut Sim, id: u64, ticks: u32) -> Vec3 {
        let from = of(s, id).com_world();
        step(s, ticks);
        (of(s, id).com_world() - from) * VOXEL_M
    }

    #[test]
    fn a_heap_is_ground_to_what_still_stirs_on_it() {
        let mut s = field();
        for i in 0..80 {
            let size = [dm(3, 2, 2), dm(2, 1, 4), dm(2, 2, 2)][i as usize % 3];
            put(&mut s, dm(22 + (i % 4) * 5, 5 + i / 16 * 5, 22 + (i / 4) % 4 * 5), size, if i % 2 == 0 { STONE } else { PLANKS });
        }
        let chip = put(&mut s, dm(30, 36, 30), dm(1, 1, 1), PLANKS);
        for t in 0..900 {
            if t > 120 {
                s.rigid.press(chip, Vec3::Y * 0.5, Vec3::ZERO);
            }
            s.step();
        }
        assert!(!of(&s, chip).sleeping);
        let awake = s.bodies.iter().filter(|b| !b.sleeping).count();
        assert!(awake < 12, "{awake} of {} are still solved", s.bodies.len());
    }

    #[test]
    fn what_is_hit_gives_way() {
        let (mut s, [stone, top, _]) = bedded();
        let ball = put(&mut s, dm(22, 5, 31), dm(4, 3, 4), STONE);
        s.bodies.iter_mut().find(|b| b.id == ball).expect("it was put there").linvel = Vec3::X * 6.0;
        let way = goes(&mut s, stone, 60);
        assert!(way.x > 0.03, "the lower one is pushed along: {way}");
        assert!(of(&s, top).com_world().y > 8.0 * RES as f32, "the upper one is carried");
        // one that touches it on the far side is no wall
        let (mut s, [stone, ..]) = bedded();
        let row: Vec<u64> = (0..3).map(|k| put(&mut s, dm(24 - 6 * k, 4, 30), dm(6, 4, 6), STONE)).collect();
        step(&mut s, 200);
        assert!(row.iter().all(|&id| of(&s, id).sleeping));
        let ball = put(&mut s, dm(4, 4, 31), dm(4, 4, 4), STONE);
        s.bodies.iter_mut().find(|b| b.id == ball).expect("it was put there").linvel = Vec3::X * 12.0;
        let way = goes(&mut s, stone, 60);
        assert!(way.x > 0.01, "a blow goes through a row: {way}");
        // and the same with a hand, slowly
        let (mut s, [_, top, _]) = bedded();
        let at = of(&s, top).com_world();
        for k in 0..60 {
            let held = of(&s, top).com_world();
            s.rigid.pull(top, held, at + Vec3::X * k as f32 * 0.4, 2000.0);
            s.step();
        }
        assert!((of(&s, top).com_world() - at).x > 8.0);
    }

    #[test]
    fn what_loses_its_hold_falls() {
        // the block under it is gone
        let (mut s, [stone, top, _]) = bedded();
        s.bodies.retain(|b| b.id != stone);
        let way = goes(&mut s, top, 90);
        assert!((way.y + 0.4).abs() < 0.02, "it falls as far as the other was high: {way}");
        // the ground under both is
        let (mut s, [stone, top, _]) = bedded();
        s.submit(Command::Edit { op_id: 9, shape: EditShape::Box { min: dm(28, 2, 28), max: dm(38, 4, 38) }, material: AIR });
        let from = of(&s, top).com_world();
        let way = goes(&mut s, stone, 90);
        assert!((way.y + 0.2).abs() < 0.02, "{way}");
        assert!(((of(&s, top).com_world() - from).y * VOXEL_M + 0.2).abs() < 0.02);
    }

    /// What lies on something that goes away does not wait for a push: a stack
    /// on a column that is gone, and a board that what lay on its other end
    /// kept from tipping (which is not ground, because it would not lie there
    /// by itself).
    #[test]
    fn what_goes_from_under_it_leaves_nothing_in_the_air() {
        let low = |s: &Sim, id: u64| of(s, id).world_aabb().0.y / RES as f32 - 4.0;
        let lies = |s: &mut Sim, restless: u64, those: &[u64]| {
            for _ in 0..200 {
                s.rigid.press(restless, Vec3::Y * 0.1, Vec3::ZERO);
                s.step();
            }
            for &id in those {
                assert!(of(s, id).bedded.is_some(), "{id} is ground, {:.1} dm up", low(s, id));
            }
        };
        let mut s = field();
        let column = put(&mut s, dm(30, 4, 30), dm(3, 12, 3), STONE);
        let stack: Vec<u64> = (0..4).map(|k| put(&mut s, dm(28, 16 + 3 * k, 28), dm(7, 3, 7), STONE)).collect();
        let restless = put(&mut s, dm(33, 4, 30), dm(2, 2, 2), PLANKS);
        lies(&mut s, restless, &stack);
        s.bodies.retain(|b| b.id != column);
        step(&mut s, 240);
        for id in stack {
            assert!(low(&s, id) < 11.0, "{id} hangs {:.1} dm up", low(&s, id));
        }
        let mut s = field();
        let foot = put(&mut s, dm(20, 4, 30), dm(4, 8, 4), STONE);
        let board = put(&mut s, dm(20, 12, 30), dm(14, 2, 4), STONE);
        let weight = put(&mut s, dm(20, 14, 30), dm(4, 14, 4), STONE);
        let restless = put(&mut s, dm(24, 4, 31), dm(2, 2, 2), PLANKS);
        lies(&mut s, restless, &[foot]);
        assert!(low(&s, board) > 7.9 && of(&s, board).bedded.is_none(), "it is held down on its foot");
        s.bodies.retain(|b| b.id != weight);
        step(&mut s, 240);
        assert!(low(&s, board) < 1.0, "its end is {:.1} dm up", low(&s, board));
    }

    /// What pushes slowly but hard is not held up by a block that is ground
    /// only as long as nothing pushes it.
    #[test]
    fn a_slow_push_is_felt() {
        let (mut s, [stone, ..]) = bedded();
        let ram = put(&mut s, dm(24, 4, 30), dm(5, 4, 6), STONE);
        step(&mut s, 30);
        let from = of(&s, stone).com_world();
        let weight = of(&s, ram).mass.mass_kg * GRAVITY_MS2;
        for _ in 0..240 {
            // (as hard as it takes for a decimetre a second, up to six times
            // what it weighs: the other two weigh four times as much)
            let v = of(&s, ram).linvel.x;
            s.rigid.press(ram, Vec3::X * weight * ((0.1 - v) * 60.0).clamp(0.0, 6.0), Vec3::ZERO);
            s.step();
        }
        let way = (of(&s, stone).com_world() - from) * VOXEL_M;
        assert!(way.x > 0.1, "{way}");
    }

    /// What is under a slab without holding it up, and presses at it, leaves it
    /// where it is until it can lift it.
    #[test]
    fn a_chip_does_not_stir_what_it_cannot_lift() {
        let mut s = field();
        for x in [24, 36] {
            put(&mut s, dm(x, 4, 30), dm(4, 3, 6), STONE);
        }
        let slab = put(&mut s, dm(24, 7, 30), dm(16, 4, 6), STONE);
        let chip = put(&mut s, dm(31, 4, 32), dm(2, 3, 2), PLANKS);
        let [own, weight] = [chip, slab].map(|id| of(&s, id).mass.mass_kg * GRAVITY_MS2);
        let press = |s: &mut Sim, share: f32, ticks: u32| {
            let from = of(s, slab).com_world().y;
            let mut loose = 0;
            for _ in 0..ticks {
                s.rigid.press(chip, Vec3::Y * (own + share * weight), Vec3::ZERO);
                s.step();
                loose += u32::from(of(s, slab).bedded.is_none());
            }
            (loose, (of(s, slab).com_world().y - from) * VOXEL_M)
        };
        press(&mut s, 0.02, 150);
        for share in [0.02, 0.3, 0.7] {
            let (loose, up) = press(&mut s, share, 120);
            assert!(loose == 0 && up.abs() < 1e-3, "{share} of its weight: loose for {loose} ticks, {up} m up");
        }
        let (_, up) = press(&mut s, 1.2, 60);
        assert!(up > 0.05, "what can lift it does: {up} m");
    }

    /// Nobody has to hit a board to tip it over its foot: it is enough to be
    /// heavy enough and to be on the end of it (96 or 48 dm³, 4 or 4.5 dm
    /// outside of the foot, against 128 dm³ that are 2 dm inside).
    #[test]
    fn what_weighs_on_its_end_tips_it() {
        for (heavy, tips) in [(dm(4, 6, 4), true), (dm(3, 4, 4), false)] {
            let mut s = field();
            put(&mut s, dm(30, 4, 30), dm(4, 6, 4), STONE);
            let board = put(&mut s, dm(24, 10, 30), dm(16, 2, 4), STONE);
            let restless = put(&mut s, dm(34, 4, 31), dm(2, 2, 2), PLANKS);
            for _ in 0..150 {
                s.rigid.press(restless, Vec3::Y * 0.1, Vec3::ZERO);
                s.step();
            }
            assert!(of(&s, board).bedded.is_some(), "it lies on its foot");
            put(&mut s, dm(24, 12, 30), heavy, STONE);
            step(&mut s, 120);
            let low = of(&s, board).world_aabb().0.y / RES as f32 - 4.0;
            assert_eq!(low < 4.0, tips, "its end is {low:.1} dm up");
        }
    }

    #[test]
    fn a_load_lifts_or_tips_or_does_neither() {
        // (it reaches 0.4 m to either side of its middle)
        let foot: Foot = std::array::from_fn(|k| 0.4 * way(k).abs().max_element());
        let at = |x: f32| Vec3::new(x, 0.0, 0.0);
        for (loads, goes) in [
            (vec![], false),
            (vec![(90.0, at(0.0))], false),
            (vec![(110.0, at(0.0))], true),
            // over the far edge: as far again, half its weight
            (vec![(45.0, at(0.4))], false),
            (vec![(55.0, at(0.4))], true),
            // that on its end, over the near one
            (vec![(-300.0, at(0.3))], false),
            (vec![(-90.0, at(0.8))], false),
            (vec![(-110.0, at(0.8))], true),
            // and with as much on the other end
            (vec![(-110.0, at(0.8)), (-110.0, at(-0.8))], false),
        ] {
            assert_eq!(lifted(&foot, 100.0, &loads), goes, "{loads:?}");
        }
        // what it leans on holds it where its middle is over nothing
        let beyond = [0.0; 8];
        assert!(!lifted(&beyond, 100.0, &[(20.0, at(0.4))]));
        // but not what goes away from under it
        assert!(settled(&beyond, 100.0, &[(20.0, at(0.4))]) && !settled(&beyond, 100.0, &[(40.0, at(0.4))]));
        // and to bed in takes more than just not to be lifted
        assert!(settled(&foot, 100.0, &[(20.0, at(0.4))]) && !settled(&foot, 100.0, &[(28.0, at(0.4))]));
    }

    #[test]
    fn it_holds_a_slight_shake_and_no_hard_one() {
        // (as for a block on the ground: it slides at its friction)
        let flat = |low: f32, out: f32| -> Vec<Rest> {
            let at = |k: i32| Vec3::new(if k & 1 == 0 { out } else { -out }, -low, if k & 2 == 0 { out } else { -out });
            (0..4).map(|k| Rest { on: None, firm: true, normal: Vec3::Y, push: 1.0, at: at(k) }).collect()
        };
        assert_eq!(holds(flat(0.2, 0.3).iter()), FRICTION);
        assert!((holds(flat(1.0, 0.2).iter()) - 0.2).abs() < 1e-3, "a slender one tips over before");
        for (shake, stays) in [(0.2, true), (0.9, false)] {
            let (mut s, [stone, top, _]) = bedded();
            let down = Vec3::NEG_Y * GRAVITY_MS2;
            for t in 0..60 {
                s.rigid.set_gravity(down + Vec3::X * GRAVITY_MS2 * shake * if t / 10 % 2 == 0 { 1.0 } else { -1.0 });
                s.step();
                let held = [stone, top].map(|id| of(&s, id).bedded.is_some());
                assert!(held == [stays; 2], "{shake} g, tick {t}: {held:?}");
            }
        }
    }

    /// Floors on columns, three storeys that nothing but their weight holds
    /// together, 1.6 t to a floor and 0.2 t to a column. When somebody hangs
    /// something on a column below, all of it stands as it stood.
    #[test]
    fn a_house_that_is_touched_stands_as_it_stood() {
        let mut s = field();
        let mut ids = vec![];
        let (tall, thick) = (16, 2);
        for storey in 0..3 {
            let up = 4 + storey * (tall + thick);
            for (x, z) in [(14, 14), (29, 14), (44, 14), (14, 36), (29, 36), (44, 36)] {
                // (a shaft between a foot and a capital)
                let (at, half) = (dm(x, up, z), 2 * RES);
                let cells = block(dm(4, tall, 4), STONE).into_iter().filter(|(c, _)| {
                    let out = IVec3::new(c.x - half, 0, c.z - half).as_vec3().length();
                    c.y < RES || c.y >= (tall - 1) * RES || out < 1.4 * RES as f32
                });
                let cells: Vec<_> = cells.map(|(c, m)| (c + at, m)).collect();
                ids.push(s.spawn_body(VoxelBody::from_world_cells(0, &cells)));
            }
            ids.push(put(&mut s, dm(12, up + tall, 12), dm(38, thick, 30), STONE));
        }
        step(&mut s, 200);
        assert!(ids.iter().all(|&id| of(&s, id).sleeping), "it lies");
        let was: Vec<Vec3> = ids.iter().map(|&id| of(&s, id).com_world()).collect();
        for (k, id) in (0..).zip(&ids[..3]) {
            // (half a cell off the shaft, as a hand puts it there)
            let at = dm(15 + 15 * k, 11, 14) - IVec3::Z * RES;
            put(&mut s, at, dm(2, 2, 1), PLANKS);
            let [b, a] = [0, 2 * RES].map(|z| (at + dm(1, 1, 0)).as_vec3() + Vec3::Z * (z as f32 + 0.5));
            s.submit(Command::Join { kind: crate::joint::JointKind::Weld as u8, a, b, length: 0.0, axis: Vec3::Y, strength: 0.0 });
            step(&mut s, 2);
            assert!(s.rigid.handles[id].jointed, "it hangs there");
        }
        for t in 0..240 {
            s.step();
            let far = ids.iter().zip(&was).map(|(&id, at)| of(&s, id).com_world().distance(*at)).fold(0.0, f32::max);
            assert!(far * VOXEL_M < 0.005, "tick {t}: {} m away", far * VOXEL_M);
        }
    }

    #[test]
    fn a_loaded_heap_lies_as_it_lay() {
        let (mut s, ids) = bedded();
        let bytes = crate::save::write_checkpoint(&s, &crate::gen::GenParams { chunks: dm(2, 2, 2), scene: crate::gen::Scene::Stored, ..Default::default() });
        let (mut back, _) = crate::save::read_checkpoint(&bytes).unwrap();
        // (nobody can press on a body before the first step)
        step(&mut s, 1);
        step(&mut back, 1);
        for t in 0..40 {
            for sim in [&mut s, &mut back] {
                sim.rigid.press(ids[2], Vec3::Y * 0.1, Vec3::ZERO);
                sim.step();
            }
            for (a, b) in s.bodies.iter().zip(&back.bodies) {
                assert_eq!((a.id, &a.bedded, a.lay.ticks), (b.id, &b.bedded, b.lay.ticks), "tick {t}");
                assert!(a.com_world().distance(b.com_world()) * VOXEL_M < 1e-4);
            }
        }
        // and there too it is only ground until something happens
        back.bodies.retain(|b| b.id != ids[0]);
        assert!(goes(&mut back, ids[1], 60).y < -0.3);
    }
}
