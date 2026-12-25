//! The parts of a finished search, built and waiting to leave the world.

use super::CellSet;
use crate::bits::{any, cells, NONE};
use crate::body::VoxelBody;
use crate::crew::Task;
use crate::fasthash::FastSet;
use crate::material::blocks_ray;
use crate::physics::Collider;
use crate::raycast::BodyBricks;
use crate::sim::crumbles;
use crate::world::{CellRun, ChangeSet, MaterialId, Patch, PreparedPatches, World, AIR, BRICK};
use glam::IVec3;
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct Prepared {
    pub bodies: Vec<Part>,
    pub crumbs: Vec<Vec<(IVec3, MaterialId)>>,
    /// What their cells leave behind in the world, and which they are.
    pub write: PreparedPatches,
    pub clear: Vec<CellRun>,
    /// The blow that cut the parts' trunk through, if one did.
    pub blow: Option<IVec3>,
    /// Cells of all parts.
    pub cells: u64,
}

/// A part that becomes a body.
pub(crate) struct Part {
    pub body: VoxelBody,
    pub collider: Collider,
    /// Its bricks in GPU form (when [`crate::sim::Sim::encode_bodies`]).
    pub gpu: Option<BodyBricks>,
    /// What was taken out of it since it was built, in its frame.
    pub lost: Vec<(IVec3, MaterialId)>,
}

/// A part starts to move the way it will topple. Which way a tree goes is
/// settled when it leaves the world.
pub(crate) fn set_off(body: &mut VoxelBody) {
    let Some(s) = body.stance() else { return };
    (body.angvel, body.linvel) = body.tip(&s, s.lean);
    if s.trunk {
        body.fall = Some(crate::fall::Fall { dir: s.lean, foot: s.foot, stump: body.to_world(s.foot).y, since: 0, down: 0, shed: 0 });
    }
}

impl Prepared {
    /// Build the bodies off the `world`.
    pub(crate) fn new(world: &World, parts: &[CellSet]) -> Self {
        let mut ready = Self::default();
        // all that leaves, parts that share a brick together
        let mut clear = vec![];
        for part in parts {
            ready.cells += part.len() as u64;
            let bricks = part.sorted();
            if let [_] = parts {
                clear.clone_from(&bricks);
            }
            if crumbles(part.len(), bricks.iter().flat_map(|(b, cells)| world.kinds_of(*b, cells))) {
                ready.crumbs.push(part.cells(world));
                continue;
            }
            // (the id is given when it is published)
            let mut body = VoxelBody::from_bricks(0, world, &bricks);
            set_off(&mut body);
            let collider = Collider::new(&body);
            ready.bodies.push(Part { body, collider, gpu: None, lost: vec![] });
        }
        if parts.len() > 1 {
            let mut all = CellSet::default();
            parts.iter().for_each(|part| all.union(part));
            clear = all.sorted();
        }
        let clear = clear.into_iter().map(|(brick, cells)| Patch { brick, cells, material: AIR }).collect::<Vec<_>>();
        ready.clear = world.changed_by(&clear);
        ready.write = world.prepare_patches(clear);
        ready
    }

    /// Encode the bodies' bricks for the GPU too.
    pub(crate) fn encode(&mut self) {
        for p in &mut self.bodies {
            p.gpu = Some(crate::raycast::GpuGrid::encode_body_bricks(&p.body));
        }
    }

    /// The parts were found and built in the land before these changes:
    /// they do without what was taken out of them since, and what turned into
    /// something else, as wood into embers, is that. `world`: the land now.
    pub(crate) fn follow(&mut self, world: &World, since: &[CellRun]) {
        let touched = CellSet::of_runs(&super::merge_runs(since.iter().map(|r| (r.start, r.len))));
        let (mut lost, mut turned) = (vec![], vec![]);
        let mut bricks = FastSet::default();
        for p in self.write.patches_mut() {
            let of = touched.of(p.brick);
            let hit = crate::bits::and(&of, &p.cells);
            if !any(&hit) {
                continue;
            }
            bricks.insert(p.brick);
            let mut gone = NONE;
            for c in cells(hit) {
                let at = p.brick * BRICK + c;
                let now = world.material(at);
                if blocks_ray(now) {
                    turned.push((at, now));
                } else {
                    gone[c.z as usize] |= 1 << (c.x + BRICK * c.y);
                    lost.push(at);
                }
            }
            // (water may be there by now)
            p.cells = crate::bits::less(&p.cells, &gone);
        }
        if bricks.is_empty() {
            return;
        }
        self.cells -= lost.len() as u64;
        let is_hit = |c: IVec3| bricks.contains(&c.div_euclid(IVec3::splat(BRICK)));
        let mut clear = ChangeSet::default();
        for r in std::mem::take(&mut self.clear) {
            if !r.segments(BRICK).any(|(first, _)| is_hit(first)) {
                Arc::make_mut(&mut clear.runs).push(r);
                continue;
            }
            for c in r.cells() {
                let now = world.material(c);
                if blocks_ray(now) {
                    clear.push_run(c, 1, now, AIR);
                }
            }
        }
        self.clear = Arc::unwrap_or_clone(clear.runs);
        for part in &mut self.crumbs {
            part.retain_mut(|(c, m)| {
                if is_hit(*c) {
                    *m = world.material(*c);
                }
                blocks_ray(*m)
            });
        }
        self.crumbs.retain(|part| !part.is_empty());
        for p in &mut self.bodies {
            let origin = p.body.pos.as_ivec3();
            let own = |c: &IVec3| Some((*c - origin, p.body.get(*c - origin))).filter(|c| c.1 != AIR);
            let now: Vec<_> = turned.iter().filter(|(c, m)| own(c).is_some_and(|was| was.1 != *m)).map(|(c, m)| (*c - origin, *m)).collect();
            let gone: Vec<IVec3> = lost.iter().filter_map(|c| Some(own(c)?.0)).collect();
            if !now.is_empty() {
                p.body.turn_cells(&now);
                p.gpu = None;
            }
            p.lost = p.body.take_cells(&gone);
        }
    }
}

/// The parts of a finished search: being built on another thread (a big
/// part, so the tick that finished the search does not build it too), or
/// built. Either way they leave the world at the same tick: the search turn
/// of tick `at` or the first one after it.
pub(crate) struct Ready {
    pub at: u64,
    pub parts: Parts,
}

pub(crate) enum Parts {
    Building(Task<Prepared>),
    Built(Prepared),
}

impl Ready {
    pub(crate) fn built(&mut self) -> bool {
        match &mut self.parts {
            Parts::Building(build) => build.done(),
            Parts::Built(_) => true,
        }
    }

    pub(crate) fn take(self) -> Prepared {
        match self.parts {
            Parts::Building(build) => build.wait(),
            Parts::Built(p) => p,
        }
    }
}
