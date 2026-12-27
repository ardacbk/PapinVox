//! Rotation of an asymmetric body about its centre of mass.
//!
//! Carry the change of angular velocity, not the velocity itself,
//! through the principal frame. A round trip of a nonzero spin at
//! every solver iteration can add energy even when the torque is zero.
use glam::{DVec3, Vec3};
use rapier3d::prelude::{RigidBody, RigidBodyHandle};
use std::collections::BTreeMap;

/// Local half steps that straddle the impulse solve.
#[derive(Default)]
pub(super) struct Spin {
    finish: Vec<(RigidBodyHandle, Vec3)>,
}

/// Euler's equation in principal axes. The coefficients are bounded by
/// one for any solid (triangle inequalities on the moments of inertia).
fn euler(inertia: DVec3, v: DVec3) -> DVec3 {
    DVec3::new((inertia.y - inertia.z) * v.y * v.z, (inertia.z - inertia.x) * v.z * v.x, (inertia.x - inertia.y) * v.x * v.y) / inertia
}

/// Rapier takes n linearized quaternion steps, each turning through
/// 2 atan(|v| dt / 2n). Combine their half-angle tangents so the change
/// in body momentum is the inverse of precisely that same rotation.
fn half_time(v: DVec3, dt: f64, n: usize) -> f64 {
    let mut h = 0.5 * dt / n as f64;
    let w2 = v.length_squared();
    for _ in 0..n.ilog2() {
        h = 2. * h / (1. - h * h * w2);
    }
    h
}

/// In principal axes let u and u + 2d be the incoming and outgoing
/// spins. At their midpoint v = u + d, I d = h (I v) × v. This is
/// perpendicular to v (no work). The change of local momentum is
/// exactly the inverse of the rotation of the body.
fn midpoint(u: DVec3, inertia: DVec3, dt: f64, n: usize) -> Option<DVec3> {
    // Work in increments. With a principal spin d = 0 exactly.
    let mut d = DVec3::ZERO;
    let tol = u.length_squared() * 1e-24;
    for _ in 0..32 {
        let mid = u + d;
        let next = euler(inertia, mid) * half_time(mid, dt, n);
        if (d - next).length_squared() <= tol {
            return Some(next);
        }
        d = next;
    }
    None
}

impl Spin {
    pub(super) fn begin(&mut self, h: RigidBodyHandle, rb: &mut RigidBody, dt: f32, n: usize, fixed_axis: bool) {
        // The gyroscopic term is perpendicular to the only allowed
        // rotation on a stationary shaft. Its support takes that moment.
        rb.enable_gyroscopic_forces(false);
        if fixed_axis || rb.is_sleeping() || rb.angvel() == Vec3::ZERO {
            return;
        }
        let mp = &rb.mass_properties().local_mprops;
        let i = mp.principal_inertia().as_dvec3();
        if i.x == i.y && i.y == i.z {
            return;
        }
        let w = rb.angvel();
        let frame = mp.principal_inertia_local_frame.as_dquat().normalize();
        let axes = rb.rotation().as_dquat().normalize() * frame;
        let u = axes.conjugate() * w.as_dvec3();
        // Fall back to the solver's built-in substeps on invalid mass data
        // or an extreme angular increment outside the fixed-point domain.
        if !n.is_power_of_two() || i.min_element() <= 0. || u.length_squared() * (dt as f64).powi(2) >= 1. {
            rb.enable_gyroscopic_forces(true);
            return;
        }
        let Some(d) = midpoint(u, i, dt as f64, n) else {
            rb.enable_gyroscopic_forces(true);
            return;
        };
        if d == DVec3::ZERO {
            return;
        }
        rb.set_angvel(w + (axes * d).as_vec3(), false);
        self.finish.push((h, (frame * d).as_vec3()));
    }

    pub(super) fn end(&mut self, bodies: &mut rapier3d::prelude::RigidBodySet) {
        for (h, delta) in self.finish.drain(..) {
            let rb = &mut bodies[h];
            if !rb.is_sleeping() {
                rb.set_angvel(rb.angvel() + rb.rotation() * delta, false);
            }
        }
    }
}

/// A turn can enter terrain well outside the initial axis-aligned
/// box. The swept region is bounded by both arc length and radius.
pub(super) fn swept_bounds(b: &super::VoxelBody, bounds: &super::Bounds, world: (Vec3, Vec3)) -> (Vec3, Vec3) {
    if b.angvel == Vec3::ZERO {
        return world;
    }
    let r = bounds.radius(b.mass.com);
    let sweep = r * b.angvel.length() * crate::sim::DT as f32;
    let com = b.com_world();
    ((world.0 - sweep).max(com - r), (world.1 + sweep).min(com + r))
}

/// The most passes of a tick, and what they may cost together, in points of
/// contact.
const MOST_PASSES: usize = 32;
const AFFORDED: usize = 2600;

/// What a pass spends on a body that collides as so many cells, next to its
/// contacts: a little for having it at all, and for looking at what is near
/// its cells, of which there is no more than for a piece the size of a door.
fn cost(cells: usize) -> usize {
    4 + cells.min(64) / 4
}

/// The points at which bodies that are awake touched something in the last
/// pass. They are what a pass takes its time for, 4 to 5 us each with the
/// search for them: 25 parts of a roof that lay on each other with 1,100
/// cells took 10 ms a pass, as did 140 with 3,700.
fn touching(pw: &rapier3d::prelude::PhysicsWorld) -> usize {
    let awake = |c| pw.colliders.get(c).and_then(|c| c.parent()).is_some_and(|b| pw.bodies.get(b).is_some_and(|b| b.is_dynamic() && !b.is_sleeping()));
    let pairs = pw.narrow_phase.contact_pairs().filter(|p| awake(p.collider1) || awake(p.collider2));
    pairs.flat_map(|p| p.manifolds()).map(|m| m.data.solver_contacts.len()).sum()
}

/// Keep the arc swept by any part of a collider within one collision cell
/// per pass. Also leave room for acceleration under the solver's 45°
/// rotation limit. Bound collision work even on a pathological impulse,
/// and in a heap: every pass goes over every body that is awake, so one
/// spinning chip among many gets as many as all of them can be [had
/// for](cost).
pub(super) fn slices(pw: &rapier3d::prelude::PhysicsWorld, handles: &BTreeMap<u64, super::Handle>) -> usize {
    let dm = crate::RES as f32;
    let cm = crate::VOXEL_M;
    let angular = std::f32::consts::FRAC_PI_6.recip().powi(2);
    let (mut rate2, mut each) = (0.0_f32, 0);
    for h in handles.values() {
        let rb = &pw.bodies[h.rb];
        if rb.is_sleeping() {
            continue;
        }
        each += cost(h.collider_cells);
        if rb.angvel() == Vec3::ZERO {
            continue;
        }
        let arm = h.bounds.radius(rb.local_center_of_mass() / cm) / dm;
        rate2 = rate2.max(rb.angvel().length_squared() * (arm * arm).max(angular));
    }
    let steps = (rate2.sqrt() * pw.integration_parameters.dt).ceil() as usize;
    if steps <= 1 {
        return 1;
    }
    steps.min((AFFORDED / (each + touching(pw)).max(1)).clamp(1, MOST_PASSES))
}
