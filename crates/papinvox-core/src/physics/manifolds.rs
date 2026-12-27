//! Build contact patches from the current geometry. A checkpoint has
//! the poses and velocities of both shapes, but no history of which
//! voxel chunks the solver visited previously. In a turning contact
//! even a small change in a lever arm can decide which face breaks.
//! Ordinary distance queries and casts use the stock dispatcher.
use super::cells::{Cells, Grid};
use glam::Vec3;
use rapier3d::prelude::{PhysicsWorld, Pose};
use rapier3d::{
    geometry::{ContactData, ContactManifold, ContactManifoldData},
    parry::{
        query::{
            details::{NormalConstraints, VoxelsShapeContactManifoldsWorkspace},
            ClosestPoints, Contact, ContactManifoldsWorkspace, DefaultQueryDispatcher, NonlinearRigidMotion, PersistentQueryDispatcher, QueryDispatcher,
            ShapeCastHit, ShapeCastOptions, ShapeDistance, ShapeIntersection, Unsupported,
        },
        shape::Shape,
    },
};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, RwLockReadGuard};

/// The solver of a world; `crowd` is set while there are many bodies awake.
pub(super) fn configure(pw: &mut PhysicsWorld, crowd: Arc<AtomicBool>) {
    // Retain stationary support contacts. For a new patch, merging
    // unrelated, parallel faces loses the identity of the hit voxel.
    pw.integration_parameters.contact_clustering = false;
    pw.integration_parameters.normalized_max_corrective_velocity = APART_MS;
    sweeps(pw, SWEEPS);
    pw.narrow_phase.set_query_dispatcher(FromGeometry { crowd });
}

/// What is in one another is moved apart this fast, metres a second. The two
/// halves of a crack share the cells of their mirrors that it went through:
/// driven out of there at once they knock the heap round them about.
const APART_MS: f32 = 0.3;

/// How often the solver goes over the contacts in each of its steps. Resolve
/// the coupled normals on a flat patch, then converge the tangential response
/// without applying friction to positional drift. Keep the solve independent
/// of the speed of other islands. In the six-axis impact trial lateral drift
/// per tick fell below 5 mm.
const SWEEPS: usize = 8;
/// In a crowd it goes over all of them this often between them, and over each
/// at least so often: a piece in the midst of a heap that slides is held by
/// its neighbours and shows no drift of millimetres. With more than so many
/// awake the steps are twice as long too. What they push one another with is
/// carried on from tick to tick then (see [`carry_on`]).
const CROWD: usize = 800;
const FEWEST: usize = 3;
const MANY: usize = 256;

fn sweeps(pw: &mut PhysicsWorld, n: usize) {
    let to_rest = (n * 5).div_ceil(8);
    pw.integration_parameters.num_internal_pgs_iterations = n - to_rest;
    pw.integration_parameters.num_internal_stabilization_iterations = to_rest;
}

/// As much as there is time for with so many bodies awake: how many steps the
/// solver takes in a tick is told.
pub(super) fn take_care(pw: &mut PhysicsWorld, crowd: &AtomicBool, awake: usize) -> usize {
    crowd.store(awake > CROWD / SWEEPS, Relaxed);
    sweeps(pw, (CROWD / awake.max(1)).clamp(FEWEST, SWEEPS));
    let steps = pw.integration_parameters.num_solver_iterations;
    if awake > MANY {
        steps.div_ceil(2)
    } else {
        steps
    }
}

struct FromGeometry {
    crowd: Arc<AtomicBool>,
}

/// The cells that a shape is made of, if it is one of ours.
enum Made<'a> {
    Land(RwLockReadGuard<'a, Cells>),
    Body(&'a Cells),
}

impl<'a> Made<'a> {
    fn of(s: &'a dyn Shape) -> Option<Self> {
        let land = s.as_shape::<super::land::Ground>().map(|g| Self::Land(g.cells()));
        land.or_else(|| s.as_shape::<Grid>().map(|g| Self::Body(&g.0)))
    }

    fn cells(&self) -> &Cells {
        match self {
            Self::Land(cells) => cells,
            Self::Body(cells) => cells,
        }
    }
}

/// Ask `f` about `a` and `b` as shapes that the library knows.
fn made_of<R>(a: &dyn Shape, b: &dyn Shape, f: impl FnOnce(&dyn Shape, &dyn Shape) -> R) -> R {
    let cells = [a, b].map(Made::of);
    let is = |s, k: usize| cells[k].as_ref().map_or(s, |c| c.cells().voxels() as &dyn Shape);
    f(is(a, 0), is(b, 1))
}

/// Do two shapes, placed like this, overlap?
pub(super) fn overlap(at: &Pose, a: &dyn Shape, to: &Pose, b: &dyn Shape) -> bool {
    FromGeometry { crowd: Arc::default() }.intersection_test(&at.inv_mul(to), a, b).is_ok_and(|r| r.intersecting)
}

/// In a crowd a contact that rests begins with what it had to push in the last
/// step: a heap is held up by hundreds of them, and none of its pieces would
/// come to rest if they had to find all of that out again every time. With few
/// bodies there is time for that, and a world goes on from where they are and
/// how they move alone, the same from a save as without one.
///
/// None begins with more than `most`, N s, whichever way it pushes. What it
/// had to before is right only as long as all that held against it still does.
/// A stone under a house that was bedded, and so was ground, bore all of that
/// and nothing says what bore the stone: when it is loose again it would be
/// shot out from there, by what it rubs with as well as by what presses.
fn carry_on(before: &[ContactManifold], now: &mut [ContactManifold], most: f32) {
    if before.is_empty() {
        return;
    }
    fn place(m: &ContactManifold, p: &rapier3d::parry::query::TrackedContact<ContactData>) -> [Vec3; 2] {
        [m.subshape_pos1().map_or(p.local_p1, |q| *q * p.local_p1), m.subshape_pos2().map_or(p.local_p2, |q| *q * p.local_p2)]
    }
    let mut old: Vec<_> = before.iter().flat_map(|m| m.points.iter().map(move |p| (place(m, p), m.local_n1, Some(p.data)))).collect();
    // (a house that lies on the ground has hundreds: in a row, so that only
    // the few that are there are looked at)
    old.sort_by(|a, b| a.0[0].x.total_cmp(&b.0[0].x));
    for m in now {
        let places: smallvec::SmallVec<[_; 4]> = m.points.iter().map(|p| place(m, p)).collect();
        let normal = m.local_n1;
        for (p, at) in m.points.iter_mut().zip(places) {
            // (one that slides is at another place of the one or the other)
            let far = |o: &[Vec3; 2]| o[0].distance_squared(at[0]).max(o[1].distance_squared(at[1]));
            let first = old.partition_point(|o| o.0[0].x < at[0].x - SAME_M);
            let there = (first..).zip(&old[first..]).take_while(|(_, o)| o.0[0].x <= at[0].x + SAME_M);
            let near = there.filter(|(_, o)| o.2.is_some() && o.1.dot(normal) > 0.9).map(|(k, o)| (far(&o.0), k)).min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, k)) = near.filter(|n| n.0 < SAME_M * SAME_M) else { continue };
            let was = old[k].2.take().expect("it is still there");
            let hard = was.warmstart_impulse.max(was.warmstart_tangent_world.length()).max(was.warmstart_twist_impulse.abs() / ARM_M);
            let keeps = KEEPS.min(most / hard.max(f32::MIN_POSITIVE));
            p.data.warmstart_impulse = was.warmstart_impulse * keeps;
            p.data.warmstart_tangent_impulse = was.warmstart_tangent_impulse * keeps;
            p.data.warmstart_twist_impulse = was.warmstart_twist_impulse * keeps;
            p.data.warmstart_tangent_world = was.warmstart_tangent_world * keeps;
        }
    }
}

/// So far from where it was in the last step a contact that rests may be found
/// again, metres.
const SAME_M: f32 = 0.003;
/// The share of its force that it begins with. What has to be carried is found
/// again at once. What two sides only press on one another with, as a stone
/// that is wedged in the hole it struck, needs no force to hold it and would
/// be kept for ever: it gives.
const KEEPS: f32 = 0.8;
/// And no more than what would get the lighter of the two going this fast,
/// metres a second. (In a step of the solver what lies there gets 0.04 to 0.08
/// from its weight: a piece can carry several times its own on every corner.)
const STARTS_MS: f32 = 0.25;
/// What twists a face does so about this far from its middle, metres.
const ARM_M: f32 = 0.1;
/// Taken for as heavy as stone, kg/m³.
const HEAVY: f32 = 2000.0;

/// About how heavy a shape is, kg. The land does not move.
fn heft(s: &dyn Shape) -> f32 {
    let volume = match Made::of(s) {
        Some(Made::Land(_)) => return f32::INFINITY,
        Some(Made::Body(cells)) => cells.volume(),
        None => s.mass_properties(1.0).mass(),
    };
    volume * HEAVY
}

impl PersistentQueryDispatcher<ContactManifoldData, ContactData> for FromGeometry {
    fn contact_manifolds(
        &self,
        t: &Pose,
        a: &dyn Shape,
        b: &dyn Shape,
        d: f32,
        manifolds: &mut Vec<ContactManifold>,
        workspace: &mut Option<ContactManifoldsWorkspace>,
    ) -> Result<(), Unsupported> {
        // The query workspace indexes the old order. Rebuild both
        // positions from the current shapes when a patch is refreshed.
        *workspace = None;
        let crowd = self.crowd.load(Relaxed);
        let had = !manifolds.is_empty();
        // The solver writes on a manifold where it keeps it among all others.
        // With that lost it takes the contact for a new one, solves it twice,
        // and looks for the old one where there is none any more. So the one
        // manifold of two simple shapes stays, without its points.
        let simple = [a, b].iter().all(|s| s.as_support_map().is_some());
        let stays = simple && manifolds.len() <= 1 && manifolds.iter().all(|m| m.subshape_pos1().is_none() && m.subshape_pos2().is_none());
        let before = if stays {
            let before = if crowd { manifolds.clone() } else { vec![] };
            manifolds.iter_mut().for_each(|m| m.points.clear());
            before
        } else {
            std::mem::take(manifolds)
        };
        if let (Some(x), Some(y)) = (Made::of(a), Made::of(b)) {
            super::cells::contacts(t, x.cells(), y.cells(), d, manifolds);
        } else {
            made_of(a, b, |a, b| DefaultQueryDispatcher.contact_manifolds(t, a, b, d, manifolds, workspace))?;
        }
        // (that there is one tells the solver that the manifolds are others
        // now, and it goes through all it has)
        if !stays && workspace.is_none() && (had || !manifolds.is_empty()) {
            *workspace = Some(ContactManifoldsWorkspace(Box::new(VoxelsShapeContactManifoldsWorkspace::<4>::new())));
        }
        if a.as_ball().or(b.as_ball()).is_some() && manifolds.len() > 1 {
            // A ball has a contact with every voxel near it. The deepest
            // one on each side of it says it all.
            let deep = |m: &ContactManifold| m.points.first().map_or(f32::MAX, |p| p.dist);
            manifolds.sort_by(|x, y| {
                deep(x).total_cmp(&deep(y)).then_with(|| x.local_n1.to_array().partial_cmp(&y.local_n1.to_array()).unwrap_or(std::cmp::Ordering::Equal))
            });
            let mut sides: smallvec::SmallVec<[Vec3; 6]> = smallvec::SmallVec::new();
            manifolds.retain(|m| {
                let new = !m.points.is_empty() && sides.iter().all(|n| n.dot(m.local_n1) < 0.8);
                sides.extend(new.then_some(m.local_n1));
                new
            });
        }
        if manifolds.len() > 1 {
            // The number and order of visited voxel chunks depend on
            // how the mirror of the land grew since the last checkpoint.
            // Order by geometry, not by the allocator's subshape ids.
            fn places(m: &ContactManifold) -> impl Iterator<Item = [f32; 3]> + '_ {
                let points = m
                    .points
                    .iter()
                    .flat_map(|p| [m.subshape_pos1().map_or(p.local_p1, |q| *q * p.local_p1), m.subshape_pos2().map_or(p.local_p2, |q| *q * p.local_p2)]);
                points.chain([m.local_n1]).map(|v| v.to_array())
            }
            manifolds.retain(|m| !m.points.is_empty());
            manifolds.sort_by(|x, y| {
                let order = |(a, b): ([f32; 3], [f32; 3])| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])).then(a[2].total_cmp(&b[2]));
                places(x).zip(places(y)).map(order).find(|o| o.is_ne()).unwrap_or_else(|| x.points.len().cmp(&y.points.len()))
            });
        }
        if crowd {
            carry_on(&before, manifolds, heft(a).min(heft(b)) * STARTS_MS);
        }
        Ok(())
    }
    fn contact_manifold_convex_convex(
        &self,
        t: &Pose,
        a: &dyn Shape,
        b: &dyn Shape,
        c: Option<&dyn NormalConstraints>,
        e: Option<&dyn NormalConstraints>,
        d: f32,
        m: &mut ContactManifold,
    ) -> Result<(), Unsupported> {
        m.points.clear();
        DefaultQueryDispatcher.contact_manifold_convex_convex(t, a, b, c, e, d, m)
    }
}

impl QueryDispatcher for FromGeometry {
    fn intersection_test(&self, p: &Pose, a: &dyn Shape, b: &dyn Shape) -> Result<ShapeIntersection, Unsupported> {
        made_of(a, b, |a, b| DefaultQueryDispatcher.intersection_test(p, a, b))
    }
    fn distance(&self, p: &Pose, a: &dyn Shape, b: &dyn Shape) -> Result<ShapeDistance, Unsupported> {
        made_of(a, b, |a, b| DefaultQueryDispatcher.distance(p, a, b))
    }
    fn contact(&self, p: &Pose, a: &dyn Shape, b: &dyn Shape, x: f32) -> Result<Option<Contact>, Unsupported> {
        made_of(a, b, |a, b| DefaultQueryDispatcher.contact(p, a, b, x))
    }
    fn closest_points(&self, p: &Pose, a: &dyn Shape, b: &dyn Shape, d: f32) -> Result<ClosestPoints, Unsupported> {
        made_of(a, b, |a, b| DefaultQueryDispatcher.closest_points(p, a, b, d))
    }
    fn cast_shapes(&self, p: &Pose, v: Vec3, a: &dyn Shape, b: &dyn Shape, opts: ShapeCastOptions) -> Result<Option<ShapeCastHit>, Unsupported> {
        made_of(a, b, |a, b| DefaultQueryDispatcher.cast_shapes(p, v, a, b, opts))
    }
    fn cast_shapes_nonlinear(
        &self,
        t1: &NonlinearRigidMotion,
        a: &dyn Shape,
        t2: &NonlinearRigidMotion,
        b: &dyn Shape,
        t: f32,
        u: f32,
        stop: bool,
    ) -> Result<Option<ShapeCastHit>, Unsupported> {
        made_of(a, b, |a, b| DefaultQueryDispatcher.cast_shapes_nonlinear(t1, a, t2, b, t, u, stop))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use rapier3d::prelude::{ColliderBuilder, RigidBodyBuilder, RigidBodyHandle, RigidBodyType};

    /// A box of 5 m without a lid, full of pieces of two boxes each, and how
    /// heavy the block is that lies on them, kg/m³.
    fn heap(crowd: bool, pieces: usize, lid: f32) -> (PhysicsWorld, Vec<RigidBodyHandle>) {
        let mut pw = PhysicsWorld::new();
        configure(&mut pw, Arc::new(AtomicBool::new(crowd)));
        let mut rng = Rng::new(17);
        for (at, half) in [
            ([0.0, -0.5, 0.0], [20.0, 0.5, 20.0]),
            ([-2.5, 4.0, 0.0], [0.5, 4.0, 3.0]),
            ([2.5, 4.0, 0.0], [0.5, 4.0, 3.0]),
            ([0.0, 4.0, -2.5], [3.0, 4.0, 0.5]),
            ([0.0, 4.0, 2.5], [3.0, 4.0, 0.5]),
        ] {
            pw.insert_collider(ColliderBuilder::cuboid(half[0], half[1], half[2]).translation(at.into()).build(), None);
        }
        let mut one = |i: usize| {
            let mut r = |lo: f32, hi: f32| lo + (hi - lo) * rng.f32();
            let half = Vec3::new(r(0.05, 0.2), r(0.05, 0.15), r(0.05, 0.2));
            let at = Vec3::new(r(-1.5, 1.5), 0.3 + i as f32 * 0.03, r(-1.5, 1.5));
            let rb = pw.insert_body(RigidBodyBuilder::dynamic().translation(at).build());
            for (half, up) in [(half, 0.0), (half / 2.0, half.y * 1.5)] {
                let shape = ColliderBuilder::cuboid(half.x, half.y, half.z).translation(Vec3::Y * up);
                pw.insert_collider(shape.density(HEAVY).friction(0.6).build(), Some(rb));
            }
            rb
        };
        let ids = (0..pieces).map(&mut one).collect();
        if lid > 0.0 {
            let rb = pw.insert_body(RigidBodyBuilder::dynamic().translation(Vec3::Y * 11.0).build());
            pw.insert_collider(ColliderBuilder::cuboid(1.4, 1.5, 1.4).density(lid).friction(0.6).build(), Some(rb));
        }
        (pw, ids)
    }

    /// What lies under a heavy load and is made ground carries all of that.
    /// When it is loose again it may be pushed aside, but is not shot out.
    #[test]
    fn what_was_ground_is_not_shot_out_from_under_a_load() {
        let (mut pw, mut ids) = heap(true, 260, 6000.0);
        let mut rng = Rng::new(5);
        let mut fastest = 0.0f32;
        for step in 0..900 {
            for id in ids.iter_mut().filter(|_| step > 200) {
                let (rb, roll) = (&mut pw.bodies[*id], rng.f32());
                if roll < 0.02 && rb.is_fixed() {
                    rb.set_body_type(RigidBodyType::Dynamic, true);
                } else if roll < 0.02 && rb.linvel().length() < 0.1 {
                    *id = super::super::bed::ground(&mut pw, *id).expect("it is there");
                }
            }
            crate::crew::solve(|| pw.step());
            if step > 200 {
                fastest = ids.iter().map(|&rb| pw.bodies[rb].linvel().length()).fold(fastest, f32::max);
            }
        }
        assert!(fastest < 6.0, "{fastest} m/s");
    }

    /// The contacts of simple shapes among themselves are each solved once:
    /// two boxes that slide side by side go as far as one that is alone.
    #[test]
    fn a_contact_between_boxes_is_solved_once() {
        for crowd in [false, true] {
            // (with one solved twice, and others where nothing is any more,
            // this does not even come to its end)
            let (mut pw, ids) = heap(crowd, 120, 0.0);
            for _ in 0..400 {
                crate::crew::solve(|| pw.step());
            }
            let lies = |rb: &RigidBodyHandle| {
                let (at, v) = (pw.bodies[*rb].translation(), pw.bodies[*rb].linvel());
                at.y > 0.0 && at.y < 3.0 && at.x.abs() < 2.0 && at.z.abs() < 2.0 && v.length() < 0.5
            };
            assert!(ids.iter().all(lies), "crowd: {crowd}");
        }
    }

    /// A shape that is made of cells, and one that is not any more, are not
    /// taken for the same two that they were.
    #[test]
    fn a_shape_that_becomes_another_is_met_anew() {
        use super::super::cells::{Cells, Grid};
        let (mut pw, ids) = heap(true, 60, 0.0);
        let cells: Vec<_> = (0..27).map(|i| glam::IVec3::new(i % 3, i / 3 % 3, i / 9) - 1).collect();
        let grid = rapier3d::prelude::SharedShape(Arc::new(Grid(Cells::new(0.1, &cells))));
        for step in 0..300 {
            let rb = &pw.bodies[ids[step / 5 % ids.len()]];
            let col = rb.colliders()[0];
            if step % 5 == 0 {
                let shape = if step % 10 == 0 { grid.clone() } else { rapier3d::prelude::SharedShape::ball(0.12) };
                pw.colliders[col].set_shape(shape);
            }
            crate::crew::solve(|| pw.step());
        }
        assert!(ids.iter().all(|&rb| pw.bodies[rb].translation().y.abs() < 6.0 && pw.bodies[rb].linvel().length() < 8.0));
    }
}
