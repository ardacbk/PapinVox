//! Resolve the two material faces of a moving contact. A pair has one
//! closing speed but two distinct contact points in its local frames.
use super::{cell_m, Handle, Impact, Physics, VoxelBody, IMPACT_SPEED_MS};
use glam::{Quat, Vec3};
use rapier3d::prelude::{Collider, Pose};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(crate) struct Collision {
    pub hit: Impact,
    /// Point in cells and inward normal on each piece. Earlier rules use
    /// the first collider's world point for both sides.
    sites: Option<[(Vec3, Vec3); 2]>,
    anchors: [Vec3; 2],
    span: [Vec3; 2],
    rotation: Quat,
}

impl Collision {
    /// The centroid can lie in a hole. The strongest actual contact
    /// provides a point on the loaded rim in each material's frame.
    pub fn land_point(&self) -> Option<Vec3> {
        self.sites.map(|_| self.anchors[1])
    }

    pub fn on_body(&self, b: &VoxelBody) -> Option<(Vec3, Vec3, crate::world::MaterialId)> {
        let side = usize::from(b.id != self.hit.body);
        let near = |point, normal| b.material_near(point, crate::res()).map(|m| (point, normal, m));
        let Some(sites) = self.sites else {
            return near(self.hit.point, if side == 0 { self.hit.normal } else { -self.hit.normal });
        };
        let (p, n) = sites[side];
        let normal = b.rot * n;
        near(b.pos + b.rot * p, normal).or_else(|| near(b.pos + b.rot * self.anchors[side], normal))
    }

    /// Solid pairs directly bearing on one another, sampled in the
    /// original contact frames, before the solver separated the bodies.
    pub fn loaded_cells(&self, body: &VoxelBody, world: &crate::world::World) -> Vec<(glam::IVec3, crate::world::MaterialId)> {
        use crate::material::blocks_ray;
        let mut cells = vec![];
        let Some([(a, _), (p, n)]) = self.sites else { return cells };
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
        let max_r = crate::impact::MAX_CRACK_M / cell_m();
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
    count: f32,
    points: [Vec3; 2],
    normal: Vec3,
    moment: f32,
    peak: f32,
    anchors: [Vec3; 2],
    span: [Vec3; 2],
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
    grid_point(frame.translation, frame.rotation * local, super::pcell_m()) * crate::res() as f32
}

impl Handle {
    /// The speed of any point on a body is at most |v| + |w|r.
    /// For a pair to close at the impact threshold, at least
    /// one body must reach half that speed, even in a head-on collision.
    pub(super) fn prepare_contact(&mut self, rb: &mut rapier3d::prelude::RigidBody, modern: bool) {
        self.pre_pose = *rb.position();
        let com = rb.center_of_mass();
        let (v, w) = if rb.is_sleeping() { (Vec3::ZERO, Vec3::ZERO) } else { (rb.linvel(), rb.angvel()) };
        self.pre = (v, w, com);
        let radius = if modern { super::spin::radius2(self.bounds, rb.local_center_of_mass() / cell_m()).sqrt() * cell_m() } else { 0.5 };
        let speed = v.length() + radius * w.length();
        self.may_hit =
            if modern { speed >= 0.5 * IMPACT_SPEED_MS } else { v.length_squared() + 0.25 * w.length_squared() >= 0.5 * IMPACT_SPEED_MS * IMPACT_SPEED_MS };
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
    /// (under the lower id if both were moving fast). Only under rule 7 and later.
    pub fn impacts(&self) -> Vec<Impact> {
        self.collisions().into_iter().map(|c| c.hit).collect()
    }

    pub(crate) fn collisions(&self) -> Vec<Collision> {
        self.reactions.as_ref().map_or_else(|| self.step_impacts(), |r| r.contacts.values().copied().collect())
    }

    pub(super) fn step_impacts(&self) -> Vec<Collision> {
        let mut out = Vec::new();
        let local = self.spin.is_some();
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
                            let (a, b, arm) = if local {
                                let x = site(c1, m.subshape_pos1(), p.local_p1);
                                let y = site(c2, m.subshape_pos2(), p.local_p2);
                                let (a, b) = if first { (x, y) } else { (y, x) };
                                (a, b, h.pre_pose * (a * cell_m()) - h.pre.2)
                            } else {
                                let p1 = m.subshape_pos1().map_or(p.local_p1, |sub| *sub * p.local_p1);
                                let at = *c1.position() * p1;
                                (at, at, at - h.pre.2)
                            };
                            let e = met.entry(other).or_default();

                            if local {
                                if p.data.impulse > e.peak {
                                    e.peak = p.data.impulse;
                                    e.anchors = [a, b];
                                }
                                e.span = if e.count == 0. { [b, b] } else { [e.span[0].min(b), e.span[1].max(b)] };
                            }
                            e.count += 1.;
                            e.points[0] += a;
                            e.points[1] += b;
                            e.normal += m.data.normal * side;
                            e.moment += arm.length_squared();
                        }
                    }
                }
            }
            for (other, patch) in met {
                let oh = other.and_then(|o| self.handles.get(&o));
                let [a, b] = patch.points.map(|p| p / patch.count);
                let n = patch.normal.normalize_or_zero();
                let (at, there) = if local { (h.pre_pose * (a * cell_m()), oh.map_or(b * cell_m(), |o| o.pre_pose * (b * cell_m()))) } else { (a, b) };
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
                        let response = if local {
                            let axes = body.pre_pose.rotation * mp.local_mprops.principal_inertia_local_frame;
                            axes * (mp.local_mprops.inv_principal_inertia * (axes.inverse() * arm))
                        } else {
                            mp.effective_world_inv_inertia * arm
                        };
                        mp.local_mprops.inv_mass + arm.dot(response)
                    })
                };
                let w = yield_of(h, at) + oh.map_or(0., |o| yield_of(o, there));
                if w > 0. {
                    let spread = (patch.moment / patch.count - (at - h.pre.2).length_squared()).max(0.);
                    let point = if !local {
                        there / cell_m()
                    } else if oh.is_some() {
                        (at + there) * (0.5 / cell_m())
                    } else {
                        b
                    };
                    let hit = Impact { body: id, other, point, normal: n, speed, energy: 0.5 * speed * speed / w, spread };
                    let sites = local.then(|| [(a, h.pre_pose.rotation.inverse() * n), (b, oh.map_or(-n, |o| o.pre_pose.rotation.inverse() * -n))]);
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
        let Some(h) = self.handles.get(&b.id) else {
            return;
        };
        let rb = &mut self.pw.bodies[h.rb];
        let p = point * cell_m();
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
}
