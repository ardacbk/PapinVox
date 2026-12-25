//! Build contact patches from the current geometry. A checkpoint has
//! the poses and velocities of both shapes, but no history of which
//! voxel chunks the solver visited previously. In a turning contact
//! even a small change in a lever arm can decide which face breaks.
//! Ordinary distance queries and casts use the stock dispatcher.
use glam::Vec3;
use rapier3d::prelude::{PhysicsWorld, Pose};
use rapier3d::{
    geometry::{ContactData, ContactManifold, ContactManifoldData},
    parry::{
        query::{
            details::NormalConstraints, ClosestPoints, Contact, ContactManifoldsWorkspace, DefaultQueryDispatcher, NonlinearRigidMotion,
            PersistentQueryDispatcher, QueryDispatcher, ShapeCastHit, ShapeCastOptions, ShapeDistance, ShapeIntersection, Unsupported,
        },
        shape::Shape,
    },
};

pub(super) fn configure(pw: &mut PhysicsWorld) {
    // Retain stationary support contacts. For a new patch, merging
    // unrelated, parallel faces loses the identity of the hit voxel.
    pw.integration_parameters.contact_clustering = false;
    // Resolve the coupled normals on a flat patch, then converge the
    // tangential response without applying friction to positional drift.
    // Keep the solve independent of the speed of other islands. In the
    // six-axis impact trial lateral drift per tick fell below 5 mm.
    pw.integration_parameters.num_internal_pgs_iterations = 3;
    pw.integration_parameters.num_internal_stabilization_iterations = 5;
    pw.narrow_phase.set_query_dispatcher(FromGeometry);
}

struct FromGeometry;

/// Ask `f` about `a` and `b`. The land's own shape only stands for the cells
/// it is made of now.
fn made_of<R>(a: &dyn Shape, b: &dyn Shape, f: impl FnOnce(&dyn Shape, &dyn Shape) -> R) -> R {
    let cells = [a, b].map(|s| s.as_shape::<super::land::Ground>().map(|g| g.cells()));
    let is = |s, k: usize| cells[k].as_deref().map_or(s, |c| c as &dyn Shape);
    f(is(a, 0), is(b, 1))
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
        manifolds.clear();
        *workspace = None;
        made_of(a, b, |a, b| DefaultQueryDispatcher.contact_manifolds(t, a, b, d, manifolds, workspace))?;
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
