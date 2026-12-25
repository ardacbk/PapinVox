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
use crate::crew::Task;
use crate::world::{ChangeSet, World};
use glam::Vec3;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock};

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
    /// how fast.
    pub rapids: Vec<(Vec3, Vec3)>,
    /// The water that bodies carry, by their ids: where in the body, and how
    /// much of it.
    pub held: Vec<(u64, Vec<(Vec3, i32)>)>,
    pub stats: WaterStats,
}

/// What a turn has to go by.
pub(crate) struct Scene {
    pub land: World,
    pub bodies: Vec<VoxelBody>,
    pub tick: u64,
    /// Where it is looked at from, cells.
    pub eye: Option<Vec3>,
}

impl Water {
    /// The last part of a tick.
    fn turn(&mut self, s: &Scene) {
        self.catch_up(&s.land);
        self.step(&s.land, &s.bodies, s.tick);
        let patches = self.show(&s.land, s.tick);
        self.shown = s.land.prepare_patches(patches);
        self.look(&s.land, s.eye);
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
        sight.rapids.clear();
        sight.rapids.extend(self.flowing().filter(|f| f.1.length_squared() > 1.0).map(|f| (f.0, f.1)));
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

/// The water of a simulation, here or away for its turn.
pub struct Worked {
    here: OnceLock<Water>,
    away: Mutex<Option<Task<Water>>>,
}

impl Worked {
    pub(crate) fn new(water: Water) -> Self {
        Self { here: OnceLock::from(water), away: Mutex::new(None) }
    }

    /// Let the water have its turn on other threads.
    pub(crate) fn send(&mut self, scene: Scene) {
        self.wait();
        let mut water = self.here.take().expect("it has just come back");
        *self.away.get_mut().expect("water") = Some(Task::new(move || {
            water.turn(&scene);
            // (the land and the bodies are the simulation's alone again)
            drop(scene);
            water
        }));
    }

    /// Wait until it is back.
    pub(crate) fn wait(&mut self) {
        if self.here.get().is_none() {
            self.here = OnceLock::from(self.fetch());
        }
    }

    /// Is it back?
    pub(crate) fn back(&mut self) -> bool {
        if self.here.get().is_none() {
            let away = self.away.get_mut().expect("water");
            let Some(turn) = away.take_if(Task::done) else { return false };
            self.here = OnceLock::from(turn.wait());
        }
        true
    }

    fn fetch(&self) -> Water {
        self.away.lock().expect("water").take().expect("it is here or away").wait()
    }
}

impl Deref for Worked {
    type Target = Water;
    fn deref(&self) -> &Water {
        self.here.get_or_init(|| self.fetch())
    }
}

impl DerefMut for Worked {
    fn deref_mut(&mut self) -> &mut Water {
        self.wait();
        self.here.get_mut().expect("it has just come back")
    }
}
