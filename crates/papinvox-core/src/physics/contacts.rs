//! Resolve the two material faces of a moving contact. A pair has one
//! closing speed but two distinct contact points in its local frames.
use super::{Handle, Impact, Physics, VoxelBody, IMPACT_SPEED_MS};
use crate::fasthash::FastMap;
use crate::joint::{End, JointKind};
use crate::{RES, VOXEL_M};
use glam::{Quat, Vec3};
use rapier3d::prelude::{Collider, Pose, RigidBodyHandle};
use smallvec::SmallVec;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(crate) struct Collision {
    pub hit: Impact,
    /// Point in cells and inward normal on each piece, in its own frame.
    sites: [(Vec3, Vec3); 2],
    anchors: [Vec3; 2],
    span: [Vec3; 2],
    rotation: Quat,
}

impl Collision {
    /// The centroid can lie in a hole. The strongest actual contact
    /// provides a point on the loaded rim in each material's frame.
    pub fn land_point(&self) -> Vec3 {
        self.anchors[1]
    }

    pub fn on_body(&self, b: &VoxelBody) -> Option<(Vec3, Vec3, crate::world::MaterialId)> {
        let side = usize::from(b.id != self.hit.body);
        let near = |point, normal| b.material_near(point, RES).map(|m| (point, normal, m));
        let (p, n) = self.sites[side];
        let normal = b.rot * n;
        near(b.pos + b.rot * p, normal).or_else(|| near(b.pos + b.rot * self.anchors[side], normal))
    }

    /// Solid pairs directly bearing on one another, sampled in the
    /// original contact frames, before the solver separated the bodies.
    pub fn loaded_cells(&self, body: &VoxelBody, world: &crate::world::World) -> Vec<(glam::IVec3, crate::world::MaterialId)> {
        use crate::material::blocks_ray;
        let mut cells = vec![];
        let [(a, _), (p, n)] = self.sites;
        if self.hit.other.is_some() {
            return cells;
        }
        let axis = n.abs();
        let w = if axis.x == axis.max_element() {
            0
        } else if axis.y >= axis.z {
            1
        } else {
            2
        };
        let (u, v) = ((w + 1) % 3, (w + 2) % 3);
        let [lo, hi] = self.span;
        let max_r = crate::impact::MAX_CRACK_M / VOXEL_M;
        if (p - lo).max(hi - p).max_element() > max_r || hi[w] - lo[w] > 1. {
            return cells;
        }
        let min = (lo - 0.5).ceil().as_ivec3();
        let max = (hi - 0.5).floor().as_ivec3();
        let back = self.rotation.inverse();
        for i in min[u]..=max[u] {
            for j in min[v]..=max[v] {
                let mut q = p;
                q[u] = i as f32 + 0.5;
                q[v] = j as f32 + 0.5;
                q[w] -= n.dot(q - p) / n[w];
                if (q - p).length_squared() > max_r * max_r {
                    continue;
                }
                let c = (q + n * 0.5).floor().as_ivec3();
                let m = world.material(c);
                let local = a + back * (q - p - n * 0.5);
                if blocks_ray(m) && blocks_ray(body.get(local.floor().as_ivec3())) && !blocks_ray(world.material((q - n * 0.5).floor().as_ivec3())) {
                    cells.push((c, m));
                }
            }
        }
        cells
    }
}

/// The contact patch between two objects, including all their colliders.
#[derive(Default)]
struct Patch {
    faces: SmallVec<[Side; 2]>,
    peak: f32,
    anchors: [Vec3; 2],
    span: [Vec3; 2],
}

/// The points of a patch that push one way. How the solver shares a load
/// between them says nothing: they bear it evenly. But a face counts for as
/// much as it pushes: a wall that something slides down touches it in far
/// more places than the ledge that stops it.
struct Side {
    normal: Vec3,
    push: f32,
    count: f32,
    points: [Vec3; 2],
    moment: f32,
}

impl Patch {
    /// The face that pushes along `normal`.
    fn face(&mut self, normal: Vec3) -> &mut Side {
        let i = self.faces.iter().position(|f| f.normal.dot(normal) > 0.999).unwrap_or_else(|| {
            self.faces.push(Side { normal, push: 0., count: 0., points: [Vec3::ZERO; 2], moment: 0. });
            self.faces.len() - 1
        });
        &mut self.faces[i]
    }

    /// The middle on each of the two, the way of the push and the mean
    /// square of the arms.
    fn sum(&self) -> ([Vec3; 2], Vec3, f32) {
        let all: f32 = self.faces.iter().map(|f| f.push).sum();
        let part = |f: &Side| f.push / all / f.count;
        let points = [0, 1].map(|k| self.faces.iter().map(|f| f.points[k] * part(f)).sum());
        let normal = self.faces.iter().map(|f| f.normal * f.push).sum::<Vec3>().normalize_or_zero();
        (points, normal, self.faces.iter().map(|f| f.moment * part(f)).sum())
    }
}

/// Convert metre-space witnesses to the collision lattice once. A
/// voxel manifold may cover part of a whole run, so neither its centre
/// nor an arbitrary point on a face is necessarily on the grid. Only
/// snap coordinates indistinguishable from a plane given the rounding
/// of the two translations, addition and division.
fn grid_point(centre: Vec3, offset: Vec3, step: f32) -> Vec3 {
    let point = (centre + offset) / step;
    let plane = point.round();
    let error = ((centre.abs() + offset.abs()) / step + point.abs()) * (2. * f32::EPSILON);
    Vec3::select((point - plane).abs().cmple(error), plane, point)
}

/// In cells relative to the parent body, or to the world for terrain.
fn site(c: &Collider, sub: Option<&Pose>, local: Vec3) -> Vec3 {
    let pose = *c.position_wrt_parent().unwrap_or_else(|| c.position());
    let frame = sub.map_or(pose, |part| pose * *part);
    grid_point(frame.translation, frame.rotation * local, VOXEL_M)
}

impl Handle {
    /// Before a step: where the body is, how it moves, and how fast any point
    /// on it does at most, |v| + |w|r. For a pair to close at the impact
    /// threshold, at least one body must reach half that speed, even in a
    /// head-on collision.
    pub(super) fn note(&mut self, rb: &rapier3d::prelude::RigidBody) -> f32 {
        self.pre_pose = *rb.position();
        let com = rb.center_of_mass();
        let (v, w) = if rb.is_sleeping() { (Vec3::ZERO, Vec3::ZERO) } else { (rb.linvel(), rb.angvel()) };
        self.pre = (v, w, com);
        let radius = self.bounds.radius(rb.local_center_of_mass() / VOXEL_M) * VOXEL_M;
        let speed = v.length() + radius * w.length();
        self.may_hit = speed >= 0.5 * IMPACT_SPEED_MS;
        speed
    }

    pub(super) fn prepare_contact(&mut self, rb: &mut rapier3d::prelude::RigidBody) {
        let speed = self.note(rb);
        // A box needs prediction before a whole voxel grid does.
        let limit = if self.boxed { 0.5 } else { 2.0 } * IMPACT_SPEED_MS;
        let ahead = if speed >= limit { super::SOFT_CCD_M } else { 0. };
        if rb.soft_ccd_prediction() != ahead {
            rb.set_soft_ccd_prediction(ahead);
        }
    }
}

impl Physics {
    /// The contacts of the last step that closed faster than
    /// [`IMPACT_SPEED_MS`], by body id. Two bodies that met are listed once
    /// (under the lower id if both were moving fast).
    pub fn impacts(&self) -> Vec<Impact> {
        self.collisions().into_iter().map(|c| c.hit).collect()
    }

    pub(crate) fn collisions(&self) -> Vec<Collision> {
        self.reactions.contacts.values().copied().collect()
    }

    pub(super) fn step_impacts(&self) -> Vec<Collision> {
        let mut out = Vec::new();
        let fast = |h: &Handle| h.may_hit;
        for (&id, h) in &self.handles {
            if !fast(h) {
                continue;
            }
            let Some(rb) = self.pw.bodies.get(h.rb) else { continue };
            let mut met = BTreeMap::<Option<u64>, Patch>::new();
            for &col in rb.colliders() {
                for pair in self.pw.narrow_phase.contact_pairs_with(col) {
                    let first = pair.collider1 == col;
                    let Some(c1) = self.pw.colliders.get(pair.collider1) else { continue };
                    let Some(c2) = self.pw.colliders.get(pair.collider2) else { continue };
                    let other_col = if first { c2 } else { c1 };
                    let other = other_col.parent().and_then(|p| self.pw.bodies.get(p)).map(|b| b.user_data as u64);
                    if other.is_some_and(|o| o == id || (o < id && self.handles.get(&o).is_some_and(fast))) {
                        continue;
                    }
                    let side = if first { -1. } else { 1. };
                    // A subshape may be a single voxel. Transform each point
                    // through its voxel and collider into the parent frame.
                    for m in pair.solver_manifolds() {
                        for p in m.points.iter().filter(|p| p.data.impulse > 0.) {
                            let x = site(c1, m.subshape_pos1(), p.local_p1);
                            let y = site(c2, m.subshape_pos2(), p.local_p2);
                            let (a, b) = if first { (x, y) } else { (y, x) };
                            let arm = h.pre_pose * (a * VOXEL_M) - h.pre.2;
                            let push = p.data.impulse;
                            let e = met.entry(other).or_default();
                            if push > e.peak {
                                e.peak = push;
                                e.anchors = [a, b];
                            }
                            e.span = if e.faces.is_empty() { [b, b] } else { [e.span[0].min(b), e.span[1].max(b)] };
                            let face = e.face(m.data.normal * side);
                            face.push += push;
                            face.count += 1.;
                            face.points[0] += a;
                            face.points[1] += b;
                            face.moment += arm.length_squared();
                        }
                    }
                }
            }
            for (other, patch) in met {
                let oh = other.and_then(|o| self.handles.get(&o));
                let ([a, b], n, moment) = patch.sum();
                let at = h.pre_pose * (a * VOXEL_M);
                let there = oh.map_or(b * VOXEL_M, |o| o.pre_pose * (b * VOXEL_M));
                let at_point = |body: &Handle, p: Vec3| body.pre.0 + body.pre.1.cross(p - body.pre.2);
                let v = at_point(h, at) - oh.map_or(Vec3::ZERO, |o| at_point(o, there));
                let speed = -v.dot(n);
                if !(speed >= IMPACT_SPEED_MS && speed.is_finite()) {
                    continue;
                }
                // Inverse mass at each contact, including the turning arm.
                let yield_of = |body: &Handle, p: Vec3| {
                    self.pw.bodies.get(body.rb).map_or(0., |rb| {
                        let mp = rb.mass_properties();
                        let arm = (p - body.pre.2).cross(n);
                        let axes = body.pre_pose.rotation * mp.local_mprops.principal_inertia_local_frame;
                        let response = axes * (mp.local_mprops.inv_principal_inertia * (axes.inverse() * arm));
                        mp.local_mprops.inv_mass + arm.dot(response)
                    })
                };
                let w = yield_of(h, at) + oh.map_or(0., |o| yield_of(o, there));
                if w > 0. {
                    let spread = (moment - (at - h.pre.2).length_squared()).max(0.);
                    let point = if oh.is_some() { (at + there) * (0.5 / VOXEL_M) } else { b };
                    let hit = Impact { body: id, other, point, normal: n, speed, energy: 0.5 * speed * speed / w, spread };
                    let sites = [(a, h.pre_pose.rotation.inverse() * n), (b, oh.map_or(-n, |o| o.pre_pose.rotation.inverse() * -n))];
                    out.push(Collision { hit, sites, anchors: patch.anchors, span: patch.span, rotation: h.pre_pose.rotation });
                }
            }
        }
        out
    }

    /// The wall gave way. Spend the residual energy on the velocity
    /// of the contact, not on translating an entire spinning body at
    /// the speed of its tip. Include the velocity left by the solver.
    pub(crate) fn follow_through(&mut self, b: &mut VoxelBody, point: Vec3, dir: Vec3, energy: f32) {
        self.stir(b.id);
        let Some(h) = self.handles.get(&b.id) else {
            return;
        };
        let rb = &mut self.pw.bodies[h.rb];
        let p = point * VOXEL_M;
        let inv = Self::point_inverse_mass(rb, p, dir);
        let speed = (2. * energy * inv).sqrt();
        let now = rb.velocity_at_point(p).dot(dir);
        if speed > 0.5 && speed > now && inv > 0. {
            rb.apply_impulse_at_point(dir * ((speed - now) / inv), p, true);
            b.linvel = rb.linvel();
            b.angvel = rb.angvel();
        }
    }
}

/// A side of a body that something touches, in the body's frame: which way
/// it pushes, what it is (a body, or the land), and where the solver has it
/// push, cells, with how many newtons. It takes a few places for all of a
/// flat face.
///
/// That may be none. To the solver a floor on six columns is as well off on
/// four of them, and when it has just woken up it is: which of them bear is a
/// matter of how a body gives, and that is not known here.
#[derive(Clone, Debug, Default)]
pub(crate) struct Face {
    pub normal: Vec3,
    pub other: Option<u64>,
    pub spots: Vec<(Vec3, f32)>,
}

impl Face {
    /// Does the solver have it push?
    pub fn bears(&self) -> bool {
        self.spots.iter().any(|s| s.1 > 0.0)
    }
}

/// What a joint is to a body that is asked what it bears.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tie {
    /// Where it is, cells of the body, and what of that it is tied to, a point
    /// of its pattern.
    pub at: Vec3,
    pub grip: Option<Vec3>,
    pub does: Ties,
}

/// In the body's frame.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Ties {
    /// It holds the body, along this line only if it is a cord.
    Holds(Option<Vec3>),
    /// Something hangs on it and touches nothing else: its weight, and what it
    /// takes to speed it up, pull there with so many newtons and turn with so
    /// many newton metres.
    Bears(Vec3, Vec3),
}

/// All that a body's contacts did to it in a tick.
#[derive(Clone, Debug, Default)]
pub(crate) struct Jolt {
    pub faces: Vec<Face>,
    /// Its joints.
    pub ties: Vec<Tie>,
    /// What crushes the leaves and twigs of a crown that lies on the ground:
    /// where, cells of the body, and with how many newtons
    /// ([`VoxelBody::cushion`]).
    ///
    /// [`VoxelBody::cushion`]: crate::body::VoxelBody::cushion
    pub crushed: Vec<(Vec3, Vec3)>,
    /// What rubs on it along those faces, newtons (that is not known of what
    /// has joints), and how it turns, rad/s, in the body's frame.
    pub rubs: Vec3,
    pub spin: Vec3,
    /// How all that sped it up, its middle in m/s² and all of it about that in
    /// rad/s², in the body's frame.
    pub speeds: (Vec3, Vec3),
    /// The motion they took from it.
    pub lost: crate::body::Motion,
}

/// What the contacts of a body come to while a tick goes on.
pub(super) struct Felt {
    /// Velocity, spin and centre of mass before.
    was: (Vec3, Vec3, Vec3),
    spin: Vec3,
    faces: Vec<Face>,
}

/// How everything with joints moved before a tick, m/s and rad/s.
pub(super) type Swung = FastMap<RigidBodyHandle, (Vec3, Vec3)>;

/// The joints that a body has, and what each of them goes to.
type Links = FastMap<RigidBodyHandle, Vec<(u64, RigidBodyHandle)>>;

/// No friction is stronger than what presses, times this.
const RUBS: f32 = 1.2;

impl Physics {
    /// The bodies that are heeded as they are before they move.
    pub(super) fn at_ease(&self) -> BTreeMap<u64, Felt> {
        let of = |&id: &u64| {
            let rb = self.pw.bodies.get(self.handles.get(&id)?.rb).filter(|rb| !rb.is_sleeping())?;
            let was = (rb.linvel(), rb.angvel(), rb.center_of_mass());
            Some((id, Felt { was, spin: rb.position().rotation.inverse() * was.1, faces: vec![] }))
        };
        self.heed.iter().filter_map(of).collect()
    }

    /// How what has joints moves, if one of the bodies that are heeded does.
    pub(super) fn swinging(&self) -> Swung {
        let jointed = |id: &u64| self.handles.get(id).is_some_and(|h| h.jointed);
        if !self.heed.iter().any(jointed) {
            return Swung::default();
        }
        let of = |h: &Handle| self.pw.bodies.get(h.rb).map(|rb| (h.rb, (rb.linvel(), rb.angvel())));
        self.handles.values().filter(|h| h.jointed).filter_map(of).collect()
    }

    fn links(&self) -> Links {
        let mut out = Links::default();
        for (&id, &(_, [a, b], _)) in &self.joints {
            out.entry(a).or_default().push((id, b));
            out.entry(b).or_default().push((id, a));
        }
        out
    }

    /// What the joints of a body are to it after a tick of `dt` seconds.
    fn ties(&self, rb: RigidBodyHandle, links: &Links, swung: &Swung, dt: f32) -> Vec<Tie> {
        let (Some(own), Some(of)) = (self.pw.bodies.get(rb), links.get(&rb)) else { return vec![] };
        let back = own.position().rotation.inverse();
        let tie = |id: u64, does: Ties| {
            let (_, [a, _], j) = &self.joints[&id];
            let side = usize::from(*a != rb);
            let End::Body { .. } = j.ends[side] else { return None };
            let at = self.anchors(id)?[side];
            Some(Tie { at: own.position().inverse_transform_point(at) / VOXEL_M, grip: j.grips[side], does })
        };
        let (mut out, mut seen) = (vec![], vec![]);
        for &(id, other) in of {
            if seen.contains(&id) {
                continue;
            }
            // all that hangs together there, and the joints it hangs on by
            let (mut hung, mut by, mut k) = (vec![other], vec![], 0);
            let mut free = true;
            while let Some(&one) = hung.get(k).filter(|_| free) {
                k += 1;
                free = self.pw.bodies.get(one).is_some_and(|b| b.is_dynamic()) && swung.contains_key(&one) && !self.touches(one);
                for &(id, next) in links.get(&one).into_iter().flatten() {
                    if next == rb {
                        by.push(id);
                    } else if !hung.contains(&next) {
                        hung.push(next);
                    }
                }
            }
            let places: Vec<Vec3> = by.iter().filter_map(|&id| Some(self.anchors(id)?[usize::from(self.joints[&id].1[0] != rb)])).collect();
            if !free || places.is_empty() {
                let cord = matches!(self.joints[&id].2.kind, JointKind::Rope | JointKind::Spring);
                let line = self.anchors(id).and_then(|[a, b]| (b - a).try_normalize()).filter(|_| cord);
                out.extend(tie(id, Ties::Holds(line.map(|l| back * l))));
                continue;
            }
            let share = 1.0 / places.len() as f32;
            let middle = places.iter().sum::<Vec3>() * share;
            let (mut force, mut turn) = (Vec3::ZERO, Vec3::ZERO);
            for b in hung.iter().filter_map(|h| Some((self.pw.bodies.get(*h)?, swung.get(h)?))) {
                let (b, (v, w)) = b;
                let mp = b.mass_properties().local_mprops;
                let frame = b.position().rotation * mp.principal_inertia_local_frame;
                let turns = |w: Vec3| frame * (mp.principal_inertia() * (frame.inverse() * w));
                let took = b.mass() * ((b.linvel() - v) / dt - self.pw.gravity) - b.user_force();
                let twist = turns(b.angvel() - w) / dt + w.cross(turns(*w)) - b.user_torque();
                force -= took;
                turn -= (b.center_of_mass() - middle).cross(took) + twist;
            }
            let does = Ties::Bears(back * force * share, back * turn * share);
            out.extend(by.iter().filter_map(|&id| tie(id, does)));
            seen.extend(by);
        }
        out
    }

    /// Where the two ends of a joint are, metres.
    fn anchors(&self, id: u64) -> Option<[Vec3; 2]> {
        let (h, rbs, _) = self.joints.get(&id)?;
        let data = &self.pw.impulse_joints.get(*h)?.data;
        let at = |k: usize, p: Vec3| Some(self.pw.bodies.get(rbs[k])?.position().transform_point(p));
        Some([at(0, data.local_frame1.translation)?, at(1, data.local_frame2.translation)?])
    }

    /// Does anything press on it?
    fn touches(&self, rb: RigidBodyHandle) -> bool {
        let of = self.pw.bodies.get(rb).into_iter().flat_map(|rb| rb.colliders());
        of.into_iter().any(|&c| self.pw.narrow_phase.contact_pairs_with(c).any(|p| p.has_any_active_contact()))
    }

    /// Add up what pushed them in the last step, or touched them without.
    pub(super) fn feel_contacts(&self, felt: &mut BTreeMap<u64, Felt>) {
        // (the solver has them lie as close as this to each other)
        let near = self.pw.integration_parameters.allowed_linear_error();
        for (id, felt) in felt {
            let Some(h) = self.handles.get(id) else { continue };
            let Some(rb) = self.pw.bodies.get(h.rb) else { continue };
            let back = h.pre_pose.rotation.inverse();
            for &col in rb.colliders() {
                for pair in self.pw.narrow_phase.contact_pairs_with(col) {
                    let first = pair.collider1 == col;
                    let there = if first { pair.collider2 } else { pair.collider1 };
                    let (Some(own), Some(there)) = (self.pw.colliders.get(col), self.pw.colliders.get(there)) else { continue };
                    let other = there.parent().and_then(|p| self.pw.bodies.get(p)).map(|b| b.user_data as u64);
                    for m in pair.solver_manifolds() {
                        let sub = if first { m.subshape_pos1() } else { m.subshape_pos2() };
                        let normal = back * (m.data.normal * if first { -1. } else { 1. });
                        for p in m.points.iter().filter(|p| p.data.impulse > 0. || p.dist < near) {
                            let same = |f: &Face| f.other == other && f.normal.dot(normal) > 0.999;
                            let face = felt.faces.iter().position(same).unwrap_or_else(|| {
                                felt.faces.push(Face { normal, other, spots: vec![] });
                                felt.faces.len() - 1
                            });
                            felt.faces[face].spots.push((site(own, sub, if first { p.local_p1 } else { p.local_p2 }), p.data.impulse));
                        }
                    }
                }
            }
        }
    }

    /// What that came to in a tick of `dt` seconds, for those that were pushed
    /// at all.
    pub(super) fn jolted(&self, felt: BTreeMap<u64, Felt>, swung: &Swung, dt: f32) -> BTreeMap<u64, Jolt> {
        let links = if swung.is_empty() { Links::default() } else { self.links() };
        let of = |(id, felt): (u64, Felt)| {
            let h = self.handles.get(&id)?;
            let rb = self.pw.bodies.get(h.rb)?;
            let mut faces = felt.faces;
            faces.iter_mut().flat_map(|f| &mut f.spots).for_each(|s| s.1 /= dt);
            let all: f32 = faces.iter().flat_map(|f| &f.spots).map(|s| s.1).sum();
            if all <= 0. {
                return None;
            }
            let (mass, (v, w, com)) = (rb.mass(), felt.was);
            let turned = rb.mass_properties().effective_world_inv_inertia * rb.user_torque();
            let linvel = v + (self.pw.gravity + rb.user_force() / mass) * dt - rb.linvel();
            let lost = crate::body::Motion { com: com / VOXEL_M, linvel, angvel: w + turned * dt - rb.angvel() };
            // what they pressed with is known, and what they did to it in all
            let pressed: Vec3 = faces.iter().map(|f| f.normal * f.spots.iter().map(|s| s.1).sum::<f32>()).sum();
            let back = rb.position().rotation.inverse();
            let speeds = [lost.linvel, lost.angvel].map(|v| back * (-v / dt));
            let rubs = if h.jointed { Vec3::ZERO } else { (speeds[0] * mass - pressed).clamp_length_max(RUBS * all) };
            let ties = if h.jointed { self.ties(h.rb, &links, swung, dt) } else { vec![] };
            let speeds = (speeds[0], speeds[1]);
            Some((id, Jolt { faces, ties, crushed: vec![], rubs, spin: felt.spin, speeds, lost }))
        };
        felt.into_iter().filter_map(of).collect()
    }
}

impl Jolt {
    /// It is not stiff, and has been stopped like this.
    pub(crate) fn give(&mut self, felt: (Vec3, Vec3)) {
        self.speeds = felt;
    }

    /// The crown of this body was crushed like this while it was pushed: what
    /// that did to it is a part of what stopped it.
    pub(crate) fn crush(&mut self, b: &crate::body::VoxelBody, crown: &[(Vec3, Vec3)]) {
        let (force, torque) = crown.iter().fold((Vec3::ZERO, Vec3::ZERO), |(f, t), &(at, own)| (f + own, t + ((at - b.mass.com) * VOXEL_M).cross(own)));
        self.speeds.0 += force / b.mass.mass_kg;
        self.speeds.1 += b.mass.inertia.inverse() * torque;
        self.crushed = crown.to_vec();
    }
}

impl Physics {
    /// What the last tick's contacts did to the bodies that are heeded.
    pub(crate) fn take_jolts(&mut self) -> BTreeMap<u64, Jolt> {
        std::mem::take(&mut self.jolts)
    }
}

/// Accumulate a full tick across shorter collision steps. A continuing
/// contact is one blow. Keep its strongest closure, including a contact
/// that has already separated by the last pass.
#[derive(Default)]
pub(super) struct Reactions {
    pub impulses: BTreeMap<u64, f32>,
    pub contacts: BTreeMap<(u64, Option<u64>), Collision>,
}

impl Reactions {
    pub fn hit(&mut self, contact: Collision) {
        let impact = contact.hit;
        let pair = match impact.other {
            Some(id) if id < impact.body => (id, Some(impact.body)),
            _ => (impact.body, impact.other),
        };
        let best = self.contacts.entry(pair).or_insert(contact);
        if impact.energy > best.hit.energy {
            *best = contact;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn witness_preserves_the_plane_and_fractional_coordinates() {
        for index in -512..=512 {
            let step = 0.1;
            let centre = Vec3::splat((index as f32 + 0.5) * step);
            let p = grid_point(centre, Vec3::new(-0.05, 0.05, 0.0125), step);
            assert_eq!(p.x, index as f32);
            assert_eq!(p.y, (index + 1) as f32);
            assert!((p.z - (index as f32 + 0.625)).abs() < 0.0001);
        }
        let centre = Vec3::splat(4.35);
        let p = grid_point(centre, Vec3::new(-0.04995, 0.04995, 0.), 0.1);
        assert!(p.x > 43. && p.y < 44. && p.z > 43.49);
    }

    /// A slab that lies slanting on a step, under tons that would slide off if
    /// they did not rub on it, lies still: nothing turns it, however hard it is
    /// squeezed.
    #[test]
    fn what_is_squeezed_and_lies_still_is_not_turned() {
        use crate::material::ids::STONE;
        use crate::scene::{block, dm};
        let mut w = crate::world::World::with_chunks(dm(2, 2, 2));
        w.fill_box(glam::IVec3::ZERO, dm(64, 4, 64), STONE);
        w.fill_box(dm(4, 4, 4), dm(24, 9, 60), STONE);
        let mut s = crate::sim::Sim::new(w);
        let mut put = |size: glam::IVec3, at: Vec3| {
            let mut b = VoxelBody::from_world_cells(0, &block(size, STONE));
            b.rot = Quat::from_rotation_z(-0.32);
            b.pos = at * RES as f32;
            s.spawn_body(b)
        };
        let slab = put(dm(16, 3, 10), Vec3::new(23.5, 9.3, 24.0));
        let load = put(dm(12, 12, 12), Vec3::new(26.4, 11.7, 23.0));
        // (they have come to rest, and nobody has put them to bed yet)
        for _ in 0..50 {
            s.step();
        }
        let (mut most, mut seen, mut squeezed) = ([0f32; 2], 0, 0f32);
        for _ in 0..20 {
            // (asleep, or taken for ground, nobody asks what pushes them)
            [slab, load].iter().for_each(|&id| s.rigid.stir(id));
            s.rigid.rouse();
            s.rigid.heed = vec![slab, load];
            s.rigid.step_falling(None, &[]);
            for (id, j) in s.rigid.take_jolts() {
                let (along, about) = j.speeds;
                most = [most[0].max((along.length() - super::super::GRAVITY_MS2).abs()), most[1].max(about.length())];
                let weight = s.bodies.iter().find(|b| b.id == id).expect("it is there").mass.mass_kg * super::super::GRAVITY_MS2;
                (seen, squeezed) = (seen + 1, squeezed.max(j.faces.iter().flat_map(|f| &f.spots).map(|p| p.1).sum::<f32>() / weight));
            }
        }
        assert!(seen > 10 && squeezed > 4.0, "{seen} times, {squeezed} of its weight at most");
        assert!(most[0] < 1.0 && most[1] < 3.0, "at rest they speed up by {most:?}");
    }

    /// A beam on two feet, with a stone hung under it by two cords, and one
    /// that stands on the ground beside it welded to its end: the one pulls at
    /// it with its weight, half of it at each cord, and the other holds it.
    #[test]
    fn what_hangs_on_a_body_pulls_at_it() {
        use crate::material::ids::STONE;
        use crate::scene::{block, dm, dmf};
        use crate::sim::Command;
        let mut w = crate::world::World::with_chunks(dm(2, 2, 2));
        w.fill_box(glam::IVec3::ZERO, dm(64, 4, 64), STONE);
        for x in [10, 34] {
            w.fill_box(dm(x, 4, 30), dm(x + 4, 24, 34), STONE);
        }
        let mut s = crate::sim::Sim::new(w);
        let mut put = |at: glam::IVec3, size: glam::IVec3| {
            let cells: Vec<_> = block(size, STONE).iter().map(|c| (c.0 + at, c.1)).collect();
            s.spawn_body(VoxelBody::from_world_cells(0, &cells))
        };
        let beam = put(dm(10, 24, 30), dm(28, 3, 4));
        let hung = put(dm(20, 14, 30), dm(8, 4, 4));
        let beside = put(dm(38, 4, 30), dm(3, 23, 4));
        let kinds = [(JointKind::Rope, dmf(21.0, 24.2, 32.0), dmf(21.0, 17.8, 32.0)), (JointKind::Rope, dmf(27.0, 24.2, 32.0), dmf(27.0, 17.8, 32.0))];
        for (kind, a, b) in kinds.into_iter().chain([(JointKind::Weld, dmf(37.8, 25.5, 32.0), dmf(38.2, 25.5, 32.0))]) {
            s.submit(Command::Join { kind: kind as u8, a, b, length: a.distance(b), axis: Vec3::X, strength: 0.0 });
        }
        for _ in 0..240 {
            s.step();
        }
        assert_eq!(s.joints.len(), 3);
        s.rigid.stir(beam);
        s.rigid.rouse();
        s.rigid.heed = vec![beam];
        s.rigid.step_falling(None, &[]);
        let jolts = s.rigid.take_jolts();
        let j = &jolts[&beam];
        let weight = s.bodies.iter().find(|b| b.id == hung).expect("it hangs there").mass.mass_kg * super::super::GRAVITY_MS2;
        let pulls: Vec<_> = j.ties.iter().filter_map(|t| if let Ties::Bears(f, m) = t.does { Some((t.at, f, m)) } else { None }).collect();
        assert_eq!(pulls.len(), 2, "{:?}", j.ties);
        for (at, f, m) in &pulls {
            assert!((*f + Vec3::Y * weight / 2.0).length() < 0.05 * weight && m.length() < 0.02 * weight, "{f} N and {m} N m at {at} for {weight} N");
        }
        let held = j.ties.iter().filter(|t| matches!(t.does, Ties::Holds(None))).count();
        assert_eq!((held, j.ties.len()), (1, 3), "{beside} holds it: {:?}", j.ties);
        assert!((j.speeds.0.y - super::super::GRAVITY_MS2).abs() < 1.0, "it lies still: {:?}", j.speeds);
    }
}
