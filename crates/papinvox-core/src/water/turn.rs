//! The water's part of a tick, worked out while the host goes on.
//!
//! It is the last of a tick and takes the land and the bodies as the rest
//! of the tick left them, so nobody has to stand by for it: the threads of
//! the ticks see to it while a frame is drawn. The next tick starts with
//! what came of it. Whoever asks for the water in between waits until it is
//! back, and so sees the same as if it had never been away. What a frame
//! shows of it is laid out ready in [`Sight`], for which nothing waits.

use super::fall::{Drop, Landing};
use super::{Chart, Water, WaterStats};
use crate::body::VoxelBody;
use crate::world::{ChangeSet, Told, World};
use glam::{IVec3, Vec2, Vec3};

/// What there is to see and to hear of the water, as the cells of the world
/// show it.
#[derive(Default)]
pub struct Sight {
    /// The surface round the eye (see [`crate::sim::Sim::watch`]).
    pub chart: Chart,
    /// What came down in the tick, and the drops that are in the air.
    pub landings: Vec<Landing>,
    pub drops: Vec<Drop>,
    /// Water that runs faster than 1 m/s: where on its surface, cells, and
    /// how fast. (Of much of it only some, here and there.)
    pub rapids: Vec<(Vec3, Vec3)>,
    /// The water that bodies carry, by their ids: where in the body, and how
    /// much of it.
    pub held: Vec<(u64, Vec<(Vec3, i32)>)>,
    pub stats: WaterStats,
}

/// Columns that are looked at for [`Sight::rapids`].
const RAPIDS: usize = 16_384;

/// What a turn has to go by.
pub(crate) struct Scene {
    pub land: World,
    pub bodies: Vec<VoxelBody>,
    pub tick: u64,
    /// Where it is looked at from, cells.
    pub eye: Option<Vec3>,
    /// How the ground speeds up, m/s² along x and z, if it shakes, and where
    /// somebody is, if the land comes and goes with them.
    pub shake: Option<Vec2>,
    pub focus: Option<IVec3>,
}

impl Water {
    /// The last part of a tick.
    pub(crate) fn turn(&mut self, s: &Scene) {
        self.catch_up(&s.land);
        self.shake(&s.land, s.shake, s.focus, s.tick);
        self.step(&s.land, &s.bodies, s.tick);
        let patches = self.show(&s.land, s.tick);
        let (shown, ()) = rayon::join(|| s.land.prepare_patches(patches, Told::Solid), || self.look(&s.land, s.eye));
        self.shown = shown;
    }

    /// The first of the next one: the world shows the water where it is now.
    pub(crate) fn arrive(&mut self, world: &mut World, sight: &mut Sight) -> ChangeSet {
        self.publish(sight);
        world.apply_patches(std::mem::take(&mut self.shown))
    }

    /// Lay out what there is to see.
    pub(crate) fn look(&mut self, world: &World, eye: Option<Vec3>) {
        let mut sight = std::mem::take(&mut self.sight);
        if let Some(eye) = eye {
            sight.chart.follow(self, world, eye);
        }
        sight.landings.clone_from(&self.air.ends.landings);
        sight.drops.clone_from(&self.air.drops);
        sight.rapids = self.rapids(1.0, RAPIDS);
        sight.held.clear();
        sight.held.extend(self.held.iter().map(|(&id, h)| (id, h.inside().collect())));
        sight.stats = self.stats;
        self.sight = sight;
    }

    /// Hand over what was laid out.
    pub(crate) fn publish(&mut self, to: &mut Sight) {
        self.sight.chart.publish(&mut to.chart);
        std::mem::swap(&mut self.sight.landings, &mut to.landings);
        std::mem::swap(&mut self.sight.drops, &mut to.drops);
        std::mem::swap(&mut self.sight.rapids, &mut to.rapids);
        std::mem::swap(&mut self.sight.held, &mut to.held);
        to.stats = self.sight.stats;
    }
}
