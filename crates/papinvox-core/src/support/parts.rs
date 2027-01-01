//! The parts of a finished search, built and waiting to leave the world.

use super::CellSet;
use crate::bits::{and, any, cells, count, less, meet, Bits, NONE};
use crate::body::VoxelBody;
use crate::crew::Task;
use crate::fasthash::FastSet;
use crate::material::blocks_ray;
use crate::physics::Collider;
use crate::raycast::BodyBricks;
use crate::sim::crumbles;
use crate::world::{MaterialId, Patch, PreparedPatches, Swap, Told, World, AIR, BRICK};
use glam::IVec3;

/// Something this big that loses cells on its way out is looked through again
/// on another thread. What is smaller takes a millisecond.
const PARTED_CELLS: u64 = 1_000_000;

#[derive(Default)]
pub(crate) struct Prepared {
    pub bodies: Vec<Part>,
    pub crumbs: Vec<Vec<(IVec3, MaterialId)>>,
    /// What their cells leave behind in the world.
    pub write: PreparedPatches,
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
    pub lost: CellSet,
}

/// A tree starts to move the way it will topple, and only a tree. Which way
/// it goes is settled when it leaves the world.
pub(crate) fn set_off(body: &mut VoxelBody) {
    let Some(s) = body.stance() else { return };
    (body.angvel, body.linvel) = body.tip(&s, s.lean);
    body.fall =
        Some(crate::fall::Fall { dir: s.lean, foot: s.foot, stump: body.to_world(s.foot).y, since: 0, down: 0, shed: 0, felt: crate::fall::Fall::STANDS });
    // (here nobody waits for it: it is asked for as soon as a limb breaks)
    body.cells.know_wood();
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
            ready.bodies.push(Part { body, collider, gpu: None, lost: CellSet::default() });
        }
        if parts.len() > 1 {
            let mut all = CellSet::default();
            parts.iter().for_each(|part| all.union(part));
            clear = all.sorted();
        }
        let clear = clear.into_iter().map(|(brick, cells)| Patch { brick, cells, material: AIR }).collect::<Vec<_>>();
        ready.write = world.prepare_patches(clear, Told::All);
        ready
    }

    /// Encode the bodies' bricks for the GPU too.
    pub(crate) fn encode(&mut self) {
        for p in &mut self.bodies {
            p.gpu = Some(crate::raycast::GpuGrid::encode_body_bricks(&p.body));
        }
    }

    /// Is there something big among them that one of the changes `since` was
    /// made to? Then what is left of it is seen to on another thread
    /// ([`Self::after`]).
    pub(crate) fn is_to_be_parted(&self, since: &[Swap]) -> bool {
        let big: Vec<&VoxelBody> = self.bodies.iter().map(|p| &p.body).filter(|b| b.solid as u64 > PARTED_CELLS).collect();
        let its = |b: &VoxelBody, s: &Swap| meet(&s.cells, &b.cells.mask(s.brick - b.pos.as_ivec3().div_euclid(IVec3::splat(BRICK))));
        since.iter().any(|s| big.iter().any(|b| its(b, s)))
    }

    /// The same after the changes `since` ([`Self::follow`]), and what the
    /// bodies have come apart into with them, each built anew.
    pub(crate) fn after(mut self, world: &World, since: &[Swap], encode: bool) -> Self {
        self.follow(world, since);
        let mut id = 1;
        for p in std::mem::take(&mut self.bodies) {
            if p.lost.is_empty() {
                self.bodies.push(p);
                continue;
            }
            let (motion, fall) = (p.body.motion(), p.body.fall);
            let parts = p.body.into_parts_round(&p.lost, motion, &mut id, crate::RES);
            let alone = parts.len() == 1;
            for mut body in parts {
                if crate::sim::goes_to_crumbs(&body) {
                    let at = body.pos.round().as_ivec3();
                    self.crumbs.push(body.solid_cells().map(|(c, m)| (at + c, m)).collect());
                    continue;
                }
                if alone {
                    body.fall = fall;
                } else {
                    (body.linvel, body.angvel) = (glam::Vec3::ZERO, glam::Vec3::ZERO);
                    set_off(&mut body);
                }
                let collider = Collider::new(&body);
                self.bodies.push(Part { body, collider, gpu: None, lost: CellSet::default() });
            }
        }
        self.write = world.prepare_patches(self.write.patches().to_vec(), Told::All);
        if encode {
            self.encode();
        }
        self
    }

    /// The parts were found and built in the land before these changes:
    /// they do without what was taken out of them since, and what turned into
    /// something else, as wood into embers, is that. `world`: the land now.
    pub(crate) fn follow(&mut self, world: &World, since: &[Swap]) {
        let mut touched = CellSet::default();
        since.iter().for_each(|s| touched.add(s.brick, &s.cells));
        let (lo, hi) = since.iter().fold((IVec3::MAX, IVec3::MIN), |(lo, hi), s| (lo.min(s.brick), hi.max(s.brick)));
        let near = |b: IVec3| b.cmpge(lo).all() && b.cmple(hi).all();
        // what of theirs is gone and what is still there, by the brick
        let (mut lost, mut left) = (vec![], vec![]);
        for p in self.write.patches_mut().iter_mut().filter(|p| near(p.brick)) {
            let hit = and(&touched.of(p.brick), &p.cells);
            if !any(&hit) {
                continue;
            }
            let solid = world.brick(p.brick).map_or(NONE, |b| b.bits_where(&blocks_ray));
            // (water may be where it is gone by now)
            let gone = less(&hit, &solid);
            p.cells = less(&p.cells, &gone);
            self.cells -= count(&gone) as u64;
            lost.push((p.brick, gone));
            left.push((p.brick, and(&hit, &solid)));
        }
        if lost.is_empty() {
            return;
        }
        if self.cells == 0 {
            // (something else took it all)
            *self = Self { blow: self.blow, ..Self::default() };
            return;
        }
        // (what they leave behind elsewhere is as it was: a house is a
        // hundred thousand bricks, and a blow hits a few of them)
        let hit: FastSet<IVec3> = lost.iter().map(|l| l.0).collect();
        for part in &mut self.crumbs {
            part.retain_mut(|(c, m)| {
                if hit.contains(&c.div_euclid(IVec3::splat(BRICK))) {
                    *m = world.material(*c);
                }
                blocks_ray(*m)
            });
        }
        self.crumbs.retain(|part| !part.is_empty());
        self.bodies.retain_mut(|p| {
            let first = p.body.pos.as_ivec3().div_euclid(IVec3::splat(BRICK));
            debug_assert_eq!((first * BRICK).as_vec3(), p.body.pos, "a part has the bricks of the land");
            let own = |of: &[(IVec3, Bits)]| -> Vec<(IVec3, Bits)> {
                let mine = of.iter().map(|(b, m)| (b - first, and(m, &p.body.cells.mask(b - first))));
                mine.filter(|(_, m)| any(m)).collect()
            };
            let (gone, left) = (own(&lost), own(&left));
            let turned = left.into_iter().flat_map(|(b, m)| cells(m).map(move |c| b * BRICK + c));
            let turned: Vec<_> = turned.map(|c| (c, world.material(first * BRICK + c))).filter(|&(c, m)| p.body.get(c) != m).collect();
            if !turned.is_empty() {
                p.body.turn_cells(&turned);
                p.gpu = None;
            }
            p.body.take_bricks(&gone);
            gone.iter().for_each(|(b, m)| p.lost.add(*b, m));
            p.body.solid > 0
        });
    }
}

/// The parts of a finished search: being built on another thread (a big
/// part, so the tick that finished the search does not build it too), or
/// built. Either way they leave the world at the same tick: the search turn
/// of tick `at` or the first one after it.
pub(crate) struct Ready {
    pub at: u64,
    pub parts: Parts,
    /// How many of the changes since were known each time they were parted
    /// anew ([`Prepared::after`]).
    pub parted: Vec<u32>,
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
