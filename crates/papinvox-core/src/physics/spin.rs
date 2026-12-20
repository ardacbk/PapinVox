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

/// Radius covering the farthest collider corner, measured in cells.
pub(super) fn radius2((lo, hi): (Vec3, Vec3), com: Vec3) -> f32 {
    (hi - com).abs().max((lo - com).abs()).length_squared()
}

/// A turn can enter terrain well outside the initial axis-aligned
/// box. The swept region is bounded by both arc length and radius.
pub(super) fn swept_bounds(b: &super::VoxelBody, bounds: (Vec3, Vec3), world: (Vec3, Vec3)) -> (Vec3, Vec3) {
    if b.angvel == Vec3::ZERO {
        return world;
    }
    let r = radius2(bounds, b.mass.com).sqrt();
    let sweep = r * b.angvel.length() * crate::sim::DT as f32;
    let com = b.com_world();
    ((world.0 - sweep).max(com - r), (world.1 + sweep).min(com + r))
}

/// Bodies solved in one tick, over all its passes, before the passes
/// are cut down: 64 bodies get all 32, 2048 and more get one.
const PASS_BUDGET: usize = 2048;

/// Keep the arc swept by a collider corner within one collision cell
/// per pass. Also leave room for acceleration under the solver's 45°
/// rotation limit. Bound collision work even on a pathological impulse,
/// and in a heap: every pass solves every body that is awake, so one
/// spinning chip among thousands gets the passes that fit in
/// [`PASS_BUDGET`] and no more.
pub(super) fn slices(pw: &rapier3d::prelude::PhysicsWorld, handles: &BTreeMap<u64, super::Handle>) -> usize {
    let dm = crate::res() as f32;
    let cm = super::cell_m();
    let angular = std::f32::consts::FRAC_PI_6.recip().powi(2);
    let mut rate2 = 0.0_f32;
    let mut awake = 0;
    for h in handles.values() {
        let rb = &pw.bodies[h.rb];
        if rb.is_sleeping() {
            continue;
        }
        awake += 1;
        if rb.angvel() == Vec3::ZERO {
            continue;
        }
        let arm2 = radius2(h.bounds, rb.local_center_of_mass() / cm) / (dm * dm);
        rate2 = rate2.max(rb.angvel().length_squared() * arm2.max(angular));
    }
    let steps = rate2.sqrt() * pw.integration_parameters.dt;
    (steps.ceil() as usize).clamp(1, (PASS_BUDGET / awake.max(1)).clamp(1, 32))
}
