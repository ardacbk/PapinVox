//! A structure as a frame: every lump of it a stiff block, held to its
//! neighbours by the faces between them, and what the loads on it do to
//! those faces.

use super::lumps::{Contact, Kinds, Side, Tile};
use super::section::{Bed, Force, Section, APART};
use super::skin::{Press, Skin, WINDS};
use super::solve::{Block, Factor, Light, Plan};
use crate::bits;
use crate::fasthash::{FastMap, FastSet};
use crate::gen::GenParams;
use crate::material::is_water;
use crate::world::{split_cell, World, BRICK, CHUNK};
use crate::{BRICK_M, RES, VOXEL_M};
use glam::{DVec3, IVec3, Vec3};
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// Standard gravity.
pub(super) const G: f64 = 9.81;

/// The loads a structure is worked out for, each by itself; what is on it at
/// any moment is a sum of them.
pub(super) const CASES: usize = 12;
/// Its weight, with the leaves that it grew.
pub(super) const WEIGHT: usize = 0;
/// All its mass pushed by 1 m/s² along x; the next is along z.
pub(super) const SHAKE: usize = 1;
/// One pascal of wind from each side ([`super::skin::WINDS`]).
pub(super) const WIND: usize = 3;
/// The water on its walls.
pub(super) const WATER: usize = 7;
/// The air outside one pascal thinner than inside.
pub(super) const BURST: usize = 8;
/// The weight of what lies on it: snow, and bodies.
pub(super) const LOAD: usize = 9;
/// Its mass pushed by 1 m/s² in the shape it sways in along x; then along z.
pub(super) const SWAY: usize = 10;

/// The pressure of a wind of `speed` m/s on what stands in it.
pub(super) fn pressure(speed: f64, living: bool) -> f64 {
    0.6125 * speed * speed * if living && speed > FURLS { (FURLS / speed).powf(FURLED) } else { 1.0 }
}

/// A face that its own weight asks more of than this goes on giving until it
/// has handed the rest over to those beside it, down to so much of its
/// stiffness: mortar creeps, joints open by a hair and earth packs. (A frame
/// that is put up at once and never gives an inch shows strains in every
/// corner that no old wall has.)
const GIVES_AT: f64 = 0.5;
const SOFTEST: f64 = 0.002;
/// The worst are eased first: in every round those that are asked more than
/// this share of what the worst round them is, which counts for this much from
/// one block to the next, so many blocks away.
const NEXT: f64 = 0.66;
const FADES: f64 = 0.8;
const ROUND: usize = 12;
/// A bond that has become this much softer in a round and is still asked this
/// much of what it was, more than it stands, has nothing beside it that could
/// take over.
const SOFTER: f64 = 0.8;
const LEFT_TO_IT: f64 = 0.97;
/// It is eased when nothing is asked more than this.
const EASED: f64 = 0.55;
/// Rounds of that, and steps to a new balance in all of them, at most: from
/// the beginning, and from what it was before something cracked. It is in
/// balance to so much of the energy in it.
const ROUNDS: usize = 12;
const STEPS: [usize; 2] = [36, 16];
const BALANCED: f64 = 1e-5;
/// Nothing sways this many times as far as the middle of a structure does.
const SWAYS: f64 = 10.0;
/// What a step towards the balance costs, for every number in the matrix that
/// is taken apart. (Twice what it multiplies: it has one thread to itself.)
const SOLVE_FLOPS: u64 = 8;
/// What a branch is asked by its own weight, at most: a tree grows as thick
/// as it has to be, though a twig may show as a row of single cells. Thicker
/// wood than this, m² (a limb of 12 cm), is as strong as it looks.
pub(super) const GROWN: f64 = 0.3;
/// A tree puts on wood where it is strained, so that it breaks nowhere before
/// a storm of so many m/s: that is what it grew up in.
const STORM: f64 = 32.0;
/// Leaves and twigs give way to a wind over so many m/s: they roll up and lie
/// down in it, and it gets that much less hold of a tree. (Vogel; measured on
/// broad-leaved trees the force grows with the speed to the power 1.3.)
const FURLS: f64 = 9.0;
const FURLED: f64 = 0.7;
pub(super) const BRANCH_M2: f64 = 0.0113;

/// Blocks worked with at most; past that, neighbours count as one.
const MOST_BLOCKS: usize = 9_000;
/// Lumps followed from one place, at most.
const MOST_LUMPS: usize = 150_000;
/// How thick the ground under a foot is that gives.
pub(super) const SOIL_M: f64 = 0.5;
/// No two blocks are nearer than this, for how stiff it is between them.
const NEAREST_M: f64 = 0.1;
/// Faces whose middles are this near to one another are of the same bed: one
/// lump further each way.
const BESIDE_M: f64 = 0.6;
/// A bond whose middle has moved less than this many cells is still the same.
const SAME: i32 = 3 * RES / 2;
/// Leaves hang on wood at most so many chunks away.
const TWIG: i32 = 3;

const CELL: f64 = VOXEL_M as f64;
const NOBODY: u32 = u32::MAX;

pub(super) type Tiles = FastMap<IVec3, Arc<Tile>>;

/// Where two chunks meet, and the chunks it was looked at in.
pub(super) struct Seam {
    a: Arc<Tile>,
    b: Arc<Tile>,
    contacts: Vec<Contact>,
}

/// By the lower chunk and the axis.
pub(super) type Seams = FastMap<(IVec3, u8), Arc<Seam>>;

/// What a survey goes by: the land as it was, and what is known of it.
#[derive(Default)]
pub(super) struct Survey {
    pub world: World,
    pub natural: Option<GenParams>,
    pub tiles: Tiles,
    pub seams: Seams,
    /// Chunks where something changed.
    pub seeds: Vec<IVec3>,
    /// Where it had cracked before ([`Frame::shut`]).
    pub shut: Arc<[Place]>,
}

/// Lumps that hang together, and what holds them to each other.
pub(super) struct Group {
    pub nodes: Vec<Node>,
    bonds: Vec<Bond>,
    pub index: FastMap<(IVec3, u16), u32>,
}

/// What came of it.
pub(super) struct Found {
    pub tiles: Tiles,
    pub seams: Seams,
    pub frames: Vec<Frame>,
}

#[derive(Clone)]
pub(super) struct Node {
    pub chunk: IVec3,
    pub lump: u16,
    pub tile: Arc<Tile>,
}

/// See [`Frame::burden`].
#[derive(Clone, Copy)]
struct Laid {
    on: u32,
    mass: f64,
    at: DVec3,
    leaf: bool,
}

#[derive(Clone)]
pub(super) struct Bond {
    /// Nodes on the lower and on the upper side, `u32::MAX` for the ground.
    pub a: u32,
    pub b: u32,
    pub neck: bool,
    /// Only a rag that a crack left hangs on it ([`Contact::rag`]).
    pub rag: bool,
    pub section: Section,
}

impl Bond {
    pub fn place(&self) -> Place {
        let (s, c) = (&self.section, (self.section.centre / CELL).round().as_ivec3());
        Place { across: (s.axis as u8, s.plane), at: [c[(s.axis + 1) % 3], c[(s.axis + 2) % 3]] }
    }

    /// The share of what it stands that `f` asks of it, for each way it can
    /// give ([`Section::shares`]).
    fn shares(&self, f: &Force, cracked: bool) -> [f64; 3] {
        if cracked {
            self.section.rub_shares(f)
        } else {
            self.section.shares(f)
        }
    }
}

/// A structure, from the ground up.
pub(super) struct Frame {
    pub nodes: Vec<Node>,
    pub bonds: Vec<Bond>,
    /// The chunks it is in, sorted, and the bricks from the lowest to the
    /// highest corner, leaves and all.
    pub chunks: Vec<IVec3>,
    bricks: (IVec3, IVec3),
    /// Which block each node is of, and the blocks: mass and centre.
    pub block: Vec<u32>,
    pub blocks: Vec<(f64, DVec3)>,
    /// How long a block is, metres.
    pub grain: f64,
    /// What lies on nodes, or hangs on them as leaves: which, kilograms,
    /// where.
    burden: Vec<Laid>,
    /// The bricks of leaves that hang on it.
    leaves: FastMap<IVec3, u32>,
    pub index: FastMap<(IVec3, u16), u32>,
    pub plan: Arc<Plan>,
    /// It has roots.
    pub living: bool,
    /// Those hold it, or something that nothing breaks does: it does not slide
    /// or tip on its feet.
    pub rooted: bool,
    /// Water stands against it.
    pub wet: bool,
    /// The height it stands at, and the middle of its feet, metres.
    pub foot: DVec3,
    /// The outline of its feet on the ground (x, z), counter-clockwise.
    pub feet: Vec<(f64, f64)>,
    /// How much of its sides is in the ground, m².
    pub sunk: f64,
    /// The bonds by where they are, and the beds of those that were asked for
    /// theirs.
    places: Places,
    beds: Vec<OnceLock<Box<Bed>>>,
    /// The bonds of something loose that had cracked before, sorted: their two
    /// sides only stand on one another.
    pub shut: Vec<u32>,
    pub mass: f64,
    /// Its cells when it was looked through.
    pub solid: u64,
}

/// What is known of its surroundings when it is worked out.
#[derive(Default)]
pub(super) struct Around {
    /// Bodies that rest on it: a place under each (global cells) and newtons.
    pub weights: Vec<(Vec3, f64)>,
    /// How the water runs past, m/s.
    pub flow: Vec3,
    /// Is there wind to be reckoned with?
    pub windy: bool,
    pub wet: bool,
    /// How soft it had become where its own weight strains it, if that is
    /// known from before.
    pub soft: Option<Arc<Soft>>,
    /// The bonds that have cracked and stand on themselves.
    pub cracked: Vec<u32>,
}

/// Where a bond is: the axis and the plane it lies across, and the cell in
/// its middle. What has cracked or been cut since is found again by that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Place {
    across: (u8, i32),
    at: [i32; 2],
}

/// The bonds of a frame by where they are.
struct Places {
    /// Those that are not of the ground.
    exactly: FastMap<Place, u32>,
    /// All those that lie across a plane.
    planes: FastMap<(u8, i32), Vec<u32>>,
}

impl Places {
    fn of(bonds: &[Bond]) -> Self {
        let mut out = Self { exactly: FastMap::default(), planes: FastMap::default() };
        for (i, b) in (0..).zip(bonds) {
            out.planes.entry((b.section.axis as u8, b.section.plane)).or_default().push(i);
            if !b.section.ground {
                out.exactly.entry(b.place()).or_insert(i);
            }
        }
        out
    }

    /// The bond at this place, if there still is one.
    fn find(&self, bonds: &[Bond], p: &Place) -> Option<u32> {
        let far = |i: u32| {
            let at = bonds[i as usize].place().at;
            (at[0] - p.at[0]).abs().max((at[1] - p.at[1]).abs())
        };
        let near = || {
            let near = |i: &&u32| !bonds[**i as usize].section.ground;
            self.planes.get(&p.across)?.iter().filter(near).map(|&i| (far(i), i)).filter(|b| b.0 <= SAME).min().map(|b| b.1)
        };
        // (nearly all of them are still right there)
        self.exactly.get(p).copied().or_else(near)
    }
}

/// How soft the bonds of a structure have become, those that have, in each
/// way that they can give ([`Section::shares`]). (Those are eased one by one.
/// It is the pressure on a joint that holds it by friction: a joint that gave
/// way to both alike would slide as before, however soft it became.)
pub(super) type Soft = Vec<(Place, [f64; 3])>;

/// What the loads do to a structure.
pub(super) struct Analysis {
    /// The force on each bond in each case.
    pub forces: Vec<[[f32; 6]; CASES]>,
    /// The share of what each bond stands that each case may take, at most.
    pub peak: Vec<[f32; CASES]>,
    /// The largest of them.
    pub top: [f32; CASES],
    /// How fast it sways by itself along x and z, radians per second.
    pub sway: [f64; 2],
    /// All of each load, and its moment about the foot.
    pub total: [(DVec3, DVec3); CASES],
    /// The wind on it is known.
    pub windy: bool,
    /// Where it has given under its own weight.
    pub soft: Arc<Soft>,
}

impl Analysis {
    /// The bonds that could be asked too much with up to a quarter more of
    /// each load than there is `now`, and that much of each.
    pub fn suspects(&self, now: &[f64; CASES]) -> ([f64; CASES], Vec<u32>) {
        let most = now.map(|c| c.abs() * 1.25 + 0.05);
        let asked = |peak: &[f32; CASES]| most.iter().zip(peak).map(|(c, p)| c * f64::from(*p)).sum::<f64>();
        (most, (0..).zip(&self.peak).filter(|(_, p)| asked(p) >= 1.0).map(|(i, _)| i).collect())
    }
}

impl Group {
    /// Does it stand on the ground?
    fn stands(&self) -> bool {
        self.bonds.iter().any(|b| b.section.ground || b.a == NOBODY || b.b == NOBODY)
    }
}

impl Survey {
    /// The same once more, to change something in it.
    pub fn fork(&self) -> Self {
        let (tiles, seams) = (self.tiles.clone(), self.seams.clone());
        Self { world: self.world.snapshot(), natural: self.natural.clone(), tiles, seams, seeds: self.seeds.clone(), shut: self.shut.clone() }
    }

    /// The same of the chunks that this box is in alone, `hi` not in it.
    pub fn within(&self, lo: IVec3, hi: IVec3) -> Self {
        let size = IVec3::splat(CHUNK);
        let (lo, hi) = (lo.div_euclid(size), (hi - 1).div_euclid(size));
        let all = (lo.z..=hi.z).flat_map(|z| (lo.y..=hi.y).flat_map(move |y| (lo.x..=hi.x).map(move |x| IVec3::new(x, y, z))));
        let (mut chunks, mut tiles, mut seams) = (vec![], Tiles::default(), Seams::default());
        for c in all {
            chunks.extend(self.world.shared_chunk(c).map(|ch| (c, ch.clone())));
            tiles.extend(self.tiles.get(&c).map(|t| (c, t.clone())));
            seams.extend((0..3).filter_map(|axis| Some(((c, axis), self.seams.get(&(c, axis))?.clone()))));
        }
        Self { world: World::of_chunks(vec![chunks]), natural: self.natural.clone(), tiles, seams, seeds: vec![], shut: self.shut.clone() }
    }

    fn tile(&mut self, c: IVec3, kinds: &Kinds) -> Option<Arc<Tile>> {
        let chunk = self.world.shared_chunk(c)?;
        if let Some(t) = self.tiles.get(&c).filter(|t| Arc::ptr_eq(&t.chunk, chunk)) {
            return Some(t.clone());
        }
        let t = Arc::new(look(chunk, c, kinds, self.natural.as_ref()));
        self.tiles.insert(c, t.clone());
        Some(t)
    }

    fn seam(&mut self, c: IVec3, axis: usize, kinds: &Kinds) -> Option<Arc<Seam>> {
        let (a, b) = (self.tile(c, kinds)?, self.tile(c + IVec3::AXES[axis], kinds)?);
        let key = (c, axis as u8);
        if let Some(s) = self.seams.get(&key).filter(|s| Arc::ptr_eq(&s.a, &a) && Arc::ptr_eq(&s.b, &b)) {
            return Some(s.clone());
        }
        let contacts = a.across(&b, c, axis, kinds);
        let s = Arc::new(Seam { a, b, contacts });
        self.seams.insert(key, s.clone());
        Some(s)
    }

    /// Look at the chunks it is asked about and find every structure that is
    /// in one of them.
    pub fn run(mut self, kinds: &Kinds) -> Found {
        let stand: Vec<Group> = self.groups(kinds).into_iter().filter(Group::stands).collect();
        let frames = stand.into_iter().map(|g| self.frame(g, MOST_BLOCKS, kinds)).collect();
        self.forget();
        Found { tiles: self.tiles, seams: self.seams, frames }
    }

    /// Everything that hangs together and is in one of those chunks.
    pub fn groups(&mut self, kinds: &Kinds) -> Vec<Group> {
        self.look_ahead(kinds);
        let mut seen: FastSet<(IVec3, u16)> = FastSet::default();
        let mut out = vec![];
        for c in std::mem::take(&mut self.seeds) {
            let Some(tile) = self.tile(c, kinds) else { continue };
            for l in 0..tile.lumps.len() as u16 {
                if !seen.contains(&(c, l)) {
                    out.extend(self.follow((c, l), &mut seen, kinds));
                }
            }
        }
        out
    }

    /// What is no longer there is forgotten.
    pub fn forget(&mut self) {
        let world = &self.world;
        self.tiles.retain(|c, t| world.shared_chunk(*c).is_some_and(|now| Arc::ptr_eq(now, &t.chunk)));
        let tiles = &self.tiles;
        let same = |c: IVec3, t: &Arc<Tile>| tiles.get(&c).is_some_and(|now| Arc::ptr_eq(now, t));
        self.seams.retain(|(c, axis), s| same(*c, &s.a) && same(*c + IVec3::AXES[*axis as usize], &s.b));
    }

    /// Look through the chunks that will be asked for, on all threads.
    fn look_ahead(&mut self, kinds: &Kinds) {
        let mut want: Vec<IVec3> =
            self.seeds.iter().flat_map(|&c| [IVec3::ZERO, IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z].map(|d| c + d)).collect();
        want.sort_unstable_by_key(|c| c.to_array());
        want.dedup();
        want.retain(|c| self.world.shared_chunk(*c).is_some_and(|now| self.tiles.get(c).is_none_or(|t| !Arc::ptr_eq(&t.chunk, now))));
        let (world, natural) = (&self.world, self.natural.as_ref());
        let made = crate::crew::share(&want.chunks(32).collect::<Vec<_>>(), |some| {
            some.iter().map(|&c| (c, Arc::new(look(world.shared_chunk(c).expect("loaded"), c, kinds, natural)))).collect::<Vec<_>>()
        });
        self.tiles.extend(made.into_iter().flatten());
        let mut seams: Vec<(IVec3, usize)> = self.seeds.iter().flat_map(|&c| (0..3).flat_map(move |a| [(c, a), (c - IVec3::AXES[a], a)])).collect();
        seams.sort_unstable_by_key(|(c, a)| (c.to_array(), *a));
        seams.dedup();
        let (tiles, old) = (&self.tiles, &self.seams);
        let made = crate::crew::share(&seams.chunks(32).collect::<Vec<_>>(), |some| {
            let seam = |&(c, axis): &(IVec3, usize)| {
                let (a, b) = (tiles.get(&c)?, tiles.get(&(c + IVec3::AXES[axis]))?);
                if old.get(&(c, axis as u8)).is_some_and(|s| Arc::ptr_eq(&s.a, a) && Arc::ptr_eq(&s.b, b)) {
                    return None;
                }
                Some(((c, axis as u8), Arc::new(Seam { a: a.clone(), b: b.clone(), contacts: a.across(b, c, axis, kinds) })))
            };
            some.iter().filter_map(seam).collect::<Vec<_>>()
        });
        self.seams.extend(made.into_iter().flatten());
    }

    /// What lump `from` is in; None if that is too much.
    fn follow(&mut self, from: (IVec3, u16), seen: &mut FastSet<(IVec3, u16)>, kinds: &Kinds) -> Option<Group> {
        let mut index: FastMap<(IVec3, u16), u32> = FastMap::default();
        let mut nodes = vec![Node { chunk: from.0, lump: from.1, tile: self.tile(from.0, kinds)? }];
        index.insert(from, 0);
        seen.insert(from);
        let mut bonds: Vec<Bond> = vec![];
        let mut next = 0;
        while next < nodes.len() {
            let (c, l) = (nodes[next].chunk, nodes[next].lump);
            let me = Side::Lump(l);
            // every bond is noted by the node that is come to first
            let mut note = |contact: &Contact, low: IVec3, high: IVec3, nodes: &mut Vec<Node>, tiles: &Tiles| {
                let mine = [(contact.a, low), (contact.b, high)];
                let mut end = [NOBODY; 2];
                let mut fresh = false;
                for (k, (side, at)) in mine.into_iter().enumerate() {
                    let Side::Lump(i) = side else {
                        fresh = true;
                        continue;
                    };
                    end[k] = *index.entry((at, i)).or_insert_with(|| {
                        seen.insert((at, i));
                        nodes.push(Node { chunk: at, lump: i, tile: tiles[&at].clone() });
                        nodes.len() as u32 - 1
                    });
                    fresh |= end[k] as usize > next;
                }
                if fresh {
                    bonds.push(Bond { a: end[0], b: end[1], neck: contact.neck, rag: contact.rag, section: contact.section.clone() });
                }
            };
            let tile = nodes[next].tile.clone();
            for own in tile.own.iter().filter(|o| o.a == me || o.b == me) {
                note(own, c, c, &mut nodes, &self.tiles);
            }
            for axis in 0..3 {
                let d = IVec3::AXES[axis];
                if let Some(s) = self.seam(c, axis, kinds) {
                    s.contacts.iter().filter(|o| o.a == me).for_each(|o| note(o, c, c + d, &mut nodes, &self.tiles));
                }
                if let Some(s) = self.seam(c - d, axis, kinds) {
                    s.contacts.iter().filter(|o| o.b == me).for_each(|o| note(o, c - d, c, &mut nodes, &self.tiles));
                }
            }
            next += 1;
            if nodes.len() > MOST_LUMPS {
                return None;
            }
        }
        Some(Group { nodes, bonds, index })
    }

    /// As a frame, of so many blocks at `most`.
    pub fn frame(&mut self, Group { nodes, bonds, index }: Group, most: usize, kinds: &Kinds) -> Frame {
        let mut chunks: Vec<IVec3> = nodes.iter().map(|n| n.chunk).collect();
        chunks.sort_unstable_by_key(|c| c.to_array());
        chunks.dedup();
        let living = nodes.iter().any(|n| n.lump().living) || self.grows(&nodes, &chunks, kinds);
        let rooted = living || bonds.iter().any(|b| (b.a == NOBODY || b.b == NOBODY) && !b.section.ground);
        let (burden, leaves) = self.burden(&nodes, &chunks, &index, living, kinds);
        let places = Places::of(&bonds);
        let mut shut: Vec<u32> = self.shut.iter().filter_map(|p| places.find(&bonds, p)).filter(|&i| !bonds[i as usize].section.of_iron()).collect();
        shut.sort_unstable();
        shut.dedup();
        let (block, blocks, grain) = blocks(&nodes, &bonds, &shut, most, living);
        let links: Vec<(u32, u32)> = links(&bonds, &block);
        let at: Vec<DVec3> = blocks.iter().map(|b| b.1).collect();
        let plan = Arc::new(Plan::new(&at, &links));
        // its feet: what presses on the ground from above
        let mut points: Vec<(f64, f64)> = vec![];
        let (mut foot, mut area, mut sunk) = (DVec3::ZERO, 0.0, 0.0);
        for b in bonds.iter().filter(|b| b.a == NOBODY || b.b == NOBODY) {
            if b.section.axis == 1 && b.a == NOBODY {
                points.extend(b.section.rim().map(|p| (p.x, p.z)));
                foot += b.section.centre * b.section.area;
                area += b.section.area;
            } else if b.section.axis != 1 {
                sunk += b.section.area;
            }
        }
        let beds = bonds.iter().map(|_| OnceLock::new()).collect();
        let mass = blocks.iter().map(|b| b.0).sum();
        let solid = nodes.iter().flat_map(|n| n.lump().layers[0]).map(u64::from).sum();
        let foot = if area > 0.0 { foot / area } else { nodes.iter().map(|n| n.at()).fold(DVec3::INFINITY, |a, b| if b.y < a.y { b } else { a }) };
        let world = &self.world;
        let wet = |c: &IVec3| {
            let near = [*c, *c + IVec3::X, *c - IVec3::X, *c + IVec3::Z, *c - IVec3::Z];
            near.into_iter().filter_map(|c| world.chunk(c)).any(|chunk| chunk.kinds().any(|b| bits::any(&b.bits_where(&is_water))))
        };
        let wet = chunks.iter().any(wet);
        let n = CHUNK / BRICK;
        let ends = chunks.iter().flat_map(|&c| [c * n, c * n + n - 1]).chain(leaves.keys().copied());
        let bricks = ends.fold((IVec3::MAX, IVec3::MIN), |(lo, hi), b| (lo.min(b), hi.max(b)));
        Frame {
            nodes,
            bonds,
            chunks,
            bricks,
            block,
            blocks,
            grain,
            burden,
            leaves,
            index,
            plan,
            living,
            rooted,
            wet,
            foot,
            feet: hull(points),
            sunk,
            places,
            shut,
            beds,
            mass,
            solid,
        }
    }

    /// Is what is all of logs a tree? Those have leaves.
    fn grows(&mut self, nodes: &[Node], chunks: &[IVec3], kinds: &Kinds) -> bool {
        let (logs, all) = nodes.iter().map(|n| n.lump()).fold((0.0, 0.0), |(logs, all), l| (logs + if l.log { l.mass } else { 0.0 }, all + l.mass));
        if logs < 0.9 * all {
            return false;
        }
        let leaves = chunks.iter().filter_map(|&c| self.tile(c, kinds)).map(|t| t.burden.iter().filter(|b| b.leaf).map(|b| f64::from(b.mass)).sum::<f64>());
        leaves.sum::<f64>() > 0.02 * all
    }

    /// What lies and hangs on the nodes.
    fn burden(
        &mut self,
        nodes: &[Node],
        chunks: &[IVec3],
        index: &FastMap<(IVec3, u16), u32>,
        living: bool,
        kinds: &Kinds,
    ) -> (Vec<Laid>, FastMap<IVec3, u32>) {
        let mut near: Vec<IVec3> = chunks.iter().flat_map(|&c| [c, c + IVec3::Y]).collect();
        let mut by_chunk: FastMap<IVec3, Vec<u32>> = FastMap::default();
        if living {
            nodes.iter().enumerate().for_each(|(i, n)| by_chunk.entry(n.chunk).or_default().push(i as u32));
            let round = |c: &IVec3| {
                (0..(2 * TWIG + 1).pow(3))
                    .map(move |i| *c + IVec3::new(i, i / (2 * TWIG + 1), i / (2 * TWIG + 1).pow(2)).rem_euclid(IVec3::splat(2 * TWIG + 1)) - TWIG)
                    .collect::<Vec<_>>()
            };
            near.extend(chunks.iter().flat_map(round));
        }
        near.sort_unstable_by_key(|c| c.to_array());
        near.dedup();
        let (mut out, mut leaves) = (vec![], FastMap::default());
        for c in near {
            let Some(tile) = self.tile(c, kinds) else { continue };
            for b in &tile.burden {
                let cell = c * CHUNK + b.at;
                let at = (cell.as_dvec3() + 0.5) * CELL;
                let on = if b.leaf {
                    let twigs = (0..=TWIG).find_map(|r| {
                        let shell = |d: IVec3| d.abs().max_element() == r;
                        let span = -r..=r;
                        let all = span.clone().flat_map(|z| span.clone().flat_map(move |y| (-r..=r).map(move |x| IVec3::new(x, y, z)))).filter(|&d| shell(d));
                        let of = all.filter_map(|d| by_chunk.get(&(c + d))).flatten().copied();
                        of.min_by(|&i, &j| nodes[i as usize].at().distance_squared(at).total_cmp(&nodes[j as usize].at().distance_squared(at)))
                    });
                    if let Some(i) = twigs {
                        leaves.insert(cell.div_euclid(IVec3::splat(BRICK)), i);
                    }
                    twigs
                } else {
                    // down to what it lies on
                    (1..=2 * CHUNK)
                        .map(|k| cell - IVec3::Y * k)
                        .find_map(|p| {
                            let m = self.world.material(p);
                            if m == crate::material::ids::SNOW || !crate::material::blocks_ray(m) {
                                return None;
                            }
                            let (chunk, local) = split_cell(p);
                            Some(self.tiles.get(&chunk).and_then(|t| t.lump_at(local)).and_then(|l| index.get(&(chunk, l)).copied()))
                        })
                        .flatten()
                };
                out.extend(on.map(|on| Laid { on, mass: f64::from(b.mass), at, leaf: b.leaf }));
            }
        }
        (out, leaves)
    }
}

fn look(chunk: &Arc<crate::world::Chunk>, c: IVec3, kinds: &Kinds, natural: Option<&GenParams>) -> Tile {
    match natural {
        // (the land's own rock goes as high as the land did)
        Some(p) => {
            let known = std::cell::RefCell::new(FastMap::<(i32, i32), i32>::default());
            let top = |x: i32, z: i32| *known.borrow_mut().entry((x, z)).or_insert_with(|| crate::gen::column(p, x + BRICK / 2, z + BRICK / 2).0 + BRICK / 2);
            Tile::new(chunk, c, kinds, Some(&top))
        }
        None => Tile::new(chunk, c, kinds, None),
    }
}

impl Node {
    pub fn lump(&self) -> &super::lumps::Lump {
        &self.tile.lumps[self.lump as usize]
    }

    /// Its centre of mass, metres.
    pub fn at(&self) -> DVec3 {
        (self.chunk * CHUNK).as_dvec3() * CELL + self.lump().centre
    }

    /// Its first cell and the one past its last, global cells.
    fn bounds(&self) -> (IVec3, IVec3) {
        let layers = &self.lump().layers;
        let end = |of: Option<usize>| of.expect("a lump has cells") as i32;
        let lo = IVec3::from_array(std::array::from_fn(|a| end(layers[a].iter().position(|n| *n > 0))));
        let hi = IVec3::from_array(std::array::from_fn(|a| end(layers[a].iter().rposition(|n| *n > 0))));
        (self.chunk * CHUNK + lo, self.chunk * CHUNK + hi + 1)
    }

    /// Does it hold this cell?
    pub fn holds(&self, cell: IVec3) -> bool {
        let (c, local) = split_cell(cell);
        c == self.chunk && super::lumps::has(&self.lump().cells, local)
    }
}

/// Take nodes that hold on to each other for one block until there are no
/// more than `most`, those next to each other first. The last is how long a
/// block is, metres.
///
/// Lumps are cut where the chunks end, and that may be along the middle of a
/// wall: two leaves of it that would have to be held together by as many
/// equations as there are for the rest. What makes no more of a block than a
/// lump that fills its chunk is one, so that a wall is the same wherever it
/// stands. (But for a tree: its twigs snap where they are thin.) Nothing is
/// one block across the bonds that are `shut`: those have cracked.
fn blocks(nodes: &[Node], bonds: &[Bond], shut: &[u32], most: usize, living: bool) -> (Vec<u32>, Vec<(f64, DVec3)>, f64) {
    let whole: Vec<&Bond> = (0..).zip(bonds).filter(|(i, b)| b.a != NOBODY && b.b != NOBODY && shut.binary_search(i).is_err()).map(|b| b.1).collect();
    let mut group = 1;
    loop {
        let mut head: Vec<u32> = (0..nodes.len() as u32).collect();
        fn find(head: &mut [u32], mut i: u32) -> u32 {
            while head[i as usize] != i {
                head[i as usize] = head[head[i as usize] as usize];
                i = head[i as usize];
            }
            i
        }
        if group > 1 {
            let of = |i: u32| (nodes[i as usize].chunk.div_euclid(IVec3::splat(group)), nodes[i as usize].lump().pane);
            for b in whole.iter().filter(|b| of(b.a) == of(b.b)) {
                let (x, y) = (find(&mut head, b.a), find(&mut head, b.b));
                head[x.max(y) as usize] = x.min(y);
            }
        } else if !living {
            let mut size: Vec<(IVec3, IVec3)> = nodes.iter().map(Node::bounds).collect();
            let close = |b: &&&Bond| !b.neck && !b.rag && !nodes[b.a as usize].lump().pane && !nodes[b.b as usize].lump().pane;
            for b in whole.iter().filter(close) {
                let (x, y) = (find(&mut head, b.a) as usize, find(&mut head, b.b) as usize);
                let both = (size[x].0.min(size[y].0), size[x].1.max(size[y].1));
                if x != y && (both.1 - both.0).max_element() <= CHUNK {
                    head[x.max(y)] = x.min(y) as u32;
                    size[x.min(y)] = both;
                }
            }
        }
        let mut block = vec![0; nodes.len()];
        let mut out: Vec<(f64, DVec3)> = vec![];
        for i in 0..nodes.len() {
            let h = find(&mut head, i as u32) as usize;
            block[i] = if h == i {
                out.push((0.0, DVec3::ZERO));
                out.len() as u32 - 1
            } else {
                block[h]
            };
            let (n, b) = (&nodes[i], &mut out[block[i] as usize]);
            b.0 += n.lump().mass;
            b.1 += n.lump().mass * n.at();
        }
        out.iter_mut().for_each(|b| b.1 /= b.0);
        if out.len() <= most || group >= 16 {
            return (block, out, f64::from(group * CHUNK) * CELL);
        }
        group *= 2;
    }
}

fn links(bonds: &[Bond], block: &[u32]) -> Vec<(u32, u32)> {
    let of = |i: u32| block[i as usize];
    let mut out: Vec<_> =
        bonds.iter().filter(|b| b.a != NOBODY && b.b != NOBODY).map(|b| (of(b.a).min(of(b.b)), of(b.a).max(of(b.b)))).filter(|l| l.0 != l.1).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The outline of points in the plane, counter-clockwise.
pub(super) fn hull(mut points: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    points.dedup();
    if points.len() < 3 {
        return points;
    }
    let turn = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
    let half = |points: &mut dyn Iterator<Item = (f64, f64)>| {
        let mut out: Vec<(f64, f64)> = vec![];
        for p in points {
            while out.len() > 1 && turn(out[out.len() - 2], out[out.len() - 1], p) <= 0.0 {
                out.pop();
            }
            out.push(p);
        }
        out.pop();
        out
    };
    let mut out = half(&mut points.iter().copied());
    out.extend(half(&mut points.iter().rev().copied()));
    out
}

/// So much of each load on a bond, together.
pub(super) fn sum(forces: &[[f32; 6]; CASES], of: &[f64; CASES]) -> Force {
    let mut out = [0.0; 6];
    for (f, c) in forces.iter().zip(of).filter(|(_, c)| **c != 0.0) {
        out.iter_mut().zip(f).for_each(|(o, f)| *o += c * f64::from(*f));
    }
    out
}

/// What a section does to a block `r` away from its centre: the stretch and
/// turn at the section by the block's own, by row.
fn arm(r: DVec3) -> [[f64; 6]; 6] {
    let mut b = [[0.0; 6]; 6];
    (0..6).for_each(|i| b[i][i] = 1.0);
    // turned by t it moves by t x r
    (b[0][4], b[0][5]) = (r.z, -r.y);
    (b[1][3], b[1][5]) = (-r.z, r.x);
    (b[2][3], b[2][4]) = (r.y, -r.x);
    b
}

/// The stiffness of a bond: on the diagonal, and between two axes.
pub(super) struct Spring {
    k: [f64; 6],
    mixed: (usize, usize, f64),
}

impl Spring {
    pub fn on(&self, d: &[f64; 6]) -> [f64; 6] {
        let mut out: [f64; 6] = std::array::from_fn(|i| self.k[i] * d[i]);
        let (u, v, k) = self.mixed;
        out[u] += k * d[v];
        out[v] += k * d[u];
        out
    }

    /// `a`ᵀ times this times `b`, by column.
    pub fn between(&self, a: &[[f64; 6]; 6], b: &[[f64; 6]; 6], sign: f64) -> Block {
        std::array::from_fn(|j| {
            let s = self.on(&std::array::from_fn(|i| b[i][j]));
            std::array::from_fn(|i| sign * (0..6).map(|k| a[k][i] * s[k]).sum::<f64>())
        })
    }
}

/// One of the blocks that a bond holds.
pub(super) struct End {
    pub block: usize,
    pub arm: [[f64; 6]; 6],
    sign: f64,
}

/// How far the ends of a bond are pulled and turned apart where the blocks
/// have moved by `x` (block, equation).
pub(super) fn stretch(ends: &[Option<End>; 2], x: impl Fn(usize, usize) -> f64) -> [f64; 6] {
    let mut d = [0.0; 6];
    for e in ends.iter().flatten() {
        let x: [f64; 6] = std::array::from_fn(|a| x(e.block, a));
        (0..6).for_each(|a| d[a] += e.sign * (0..6).map(|c| e.arm[a][c] * x[c]).sum::<f64>());
    }
    d
}

/// On its diagonal, and (row, column) beside it.
pub(super) type Matrix = (Vec<Block>, Vec<(u32, u32, Block)>);

/// What holds two blocks to one another, or one to the ground: how far off the
/// middle of each that is, and how it pushes back when they have moved. What
/// that comes to for all of them is told sooner by these than by the matrix
/// that they add up to.
struct Tie {
    /// (`NOBODY` for the ground)
    blocks: [u32; 2],
    arms: [DVec3; 2],
    spring: Spring,
}

/// How far each block has moved and turned, or what pushes on it.
type Far = Vec<[f64; 6]>;

impl Tie {
    /// What it bears where they have moved by `x`.
    fn bears(&self, x: &[[f64; 6]]) -> Force {
        let end = |k: usize| {
            let Some(x) = x.get(self.blocks[k] as usize) else { return (DVec3::ZERO, DVec3::ZERO) };
            let turn = DVec3::new(x[3], x[4], x[5]);
            (DVec3::new(x[0], x[1], x[2]) + turn.cross(self.arms[k]), turn)
        };
        let (a, b) = (end(0), end(1));
        let (far, turned) = (b.0 - a.0, b.1 - a.1);
        self.spring.on(&[far.x, far.y, far.z, turned.x, turned.y, turned.z])
    }

    /// And what that does to the two.
    fn pulls(&self, f: &Force, out: &mut [[f64; 6]]) {
        let (force, moment) = (DVec3::new(f[0], f[1], f[2]), DVec3::new(f[3], f[4], f[5]));
        for (k, sign) in [(0, -1.0), (1, 1.0)] {
            let Some(out) = out.get_mut(self.blocks[k] as usize) else { continue };
            let m = moment + self.arms[k].cross(force);
            out.iter_mut().zip([force.x, force.y, force.z, m.x, m.y, m.z]).for_each(|(o, f)| *o += sign * f);
        }
    }
}

/// Bring what is held by `ties`, each as `soft` as it is, into balance with
/// its `load` from where it has moved to, `x`, in so many steps at `most`;
/// `like` is the matrix of something much like it. Returns the steps it took.
/// (Conjugate gradients.)
fn settle(like: &Light, ties: &[Option<(Tie, &Section)>], soft: &[[f64; 3]], load: &[[f64; 6]], x: &mut [[f64; 6]], most: usize) -> usize {
    let times = |x: &[[f64; 6]]| -> Far {
        let mut out: Far = vec![[0.0; 6]; x.len()];
        for (tie, soft) in ties.iter().zip(soft) {
            if let Some((tie, section)) = tie {
                tie.pulls(&section.eased(&tie.bears(x), soft), &mut out);
            }
        }
        out
    };
    let dot = |a: &[[f64; 6]], b: &[[f64; 6]]| a.iter().flatten().zip(b.iter().flatten()).map(|(a, b)| a * b).sum::<f64>();
    let add = |a: &mut [[f64; 6]], f: f64, b: &[[f64; 6]]| a.iter_mut().flatten().zip(b.iter().flatten()).for_each(|(a, b)| *a += f * b);
    let mut left = load.to_vec();
    add(&mut left, -1.0, &times(x));
    let near = |left: &Far| {
        let mut z = left.clone();
        like.solve(&mut z);
        z
    };
    let mut z = near(&left);
    let mut way = z.clone();
    let mut size = dot(&left, &z);
    let enough = BALANCED * dot(load, x).abs();
    for step in 0..most {
        if size <= enough {
            return step;
        }
        let goes = times(&way);
        let far = size / dot(&way, &goes);
        add(x, far, &way);
        let was = left.clone();
        add(&mut left, -far, &goes);
        z = near(&left);
        // (what it is likened to is only near to what it was taken from: that
        // much of the last way is kept as leads away from it still)
        let next = dot(&left, &z);
        let keeps = ((next - dot(&was, &z)) / size).max(0.0);
        way.iter_mut().flatten().zip(z.iter().flatten()).for_each(|(w, z)| *w = z + keeps * *w);
        size = next;
    }
    most
}

impl Frame {
    pub fn flops(&self) -> u64 {
        self.plan.flops
    }

    /// What it takes to find out how it gives, besides.
    pub fn eases(&self, known: bool) -> u64 {
        if self.living {
            0
        } else {
            (STEPS[usize::from(known)] + ROUNDS) as u64 * self.plan.fill * SOLVE_FLOPS
        }
    }

    /// Is this place (metres) in it or beside it?
    pub fn near(&self, at: DVec3) -> bool {
        let b = (at / f64::from(BRICK_M)).floor().as_ivec3();
        (b + 8).cmpge(self.bricks.0).all() && (b - 8).cmple(self.bricks.1).all()
    }

    /// The node that holds this cell.
    pub fn node_at(&self, cell: IVec3) -> Option<u32> {
        let (c, local) = split_cell(cell);
        let of = |i: u32| self.nodes.get(i as usize);
        // (the lumps of a chunk are few)
        (0..)
            .map_while(|l| Some((l, self.index.get(&(c, l)).copied())))
            .take(64)
            .find_map(|(_, i)| i.filter(|&i| of(i).is_some_and(|n| super::lumps::has(&n.lump().cells, local))))
    }

    /// What a bond holds with as it was built.
    pub fn spring(&self, b: &Bond) -> Spring {
        let s = &b.section;
        let length = match (b.a, b.b) {
            (NOBODY, _) | (_, NOBODY) => SOIL_M,
            (a, b) => (self.nodes[b as usize].at() - self.nodes[a as usize].at())[s.axis].abs().max(NEAREST_M),
        };
        let (k, mixed) = s.stiffness(length);
        Spring { k, mixed: (3 + (s.axis + 1) % 3, 3 + (s.axis + 2) % 3, mixed) }
    }

    /// Where a bond is.
    pub fn place(&self, bond: u32) -> Place {
        self.bonds[bond as usize].place()
    }

    /// The bonds at these places, where there still are some.
    pub fn at_places<'a>(&self, places: impl Iterator<Item = &'a Place>) -> Vec<Option<u32>> {
        places.map(|p| self.places.find(&self.bonds, p)).collect()
    }

    /// What a crack in this bond moves on.
    pub fn bed(&self, bond: u32) -> &Bed {
        self.beds[bond as usize].get_or_init(|| Box::new(self.bed_of(bond)))
    }

    fn bed_of(&self, bond: u32) -> Bed {
        let s = &self.bonds[bond as usize].section;
        let beside = |i: &u32| {
            let Bond { section: o, rag, .. } = &self.bonds[*i as usize];
            *i == bond || !(o.ground || *rag) && (o.centre - s.centre).abs().max_element() < BESIDE_M
        };
        let of = self.places.planes[&(s.axis as u8, s.plane)].iter().copied().filter(beside).collect();
        Bed::new(of, |i| &self.bonds[i as usize].section)
    }

    fn softened(&self, soft: &[[f64; 3]]) -> Soft {
        (0..).zip(soft).filter(|(_, s)| s.iter().any(|s| *s < 1.0)).map(|(i, s)| (self.place(i), *s)).collect()
    }

    fn as_soft_as(&self, soft: &Soft) -> Vec<[f64; 3]> {
        let mut out = vec![[1.0; 3]; self.bonds.len()];
        for (i, s) in self.at_places(soft.iter().map(|s| &s.0)).into_iter().zip(soft) {
            if let Some(i) = i {
                out[i as usize].iter_mut().zip(s.1).for_each(|(o, s)| *o = s.min(*o));
            }
        }
        out
    }

    /// The blocks a bond is between; None if that is one and the same. (What
    /// is taken for one block has nothing between its halves.)
    pub fn ends(&self, b: &Bond) -> Option<[Option<End>; 2]> {
        let end = |i: u32, sign: f64| {
            (i != NOBODY).then(|| {
                let block = self.block[i as usize] as usize;
                End { block, arm: arm(b.section.centre - self.blocks[block].1), sign }
            })
        };
        let ends = [end(b.a, -1.0), end(b.b, 1.0)];
        (!matches!(&ends, [Some(a), Some(b)] if a.block == b.block)).then_some(ends)
    }

    /// What a bond holds the blocks with that it is between.
    fn tie<'a>(&self, b: &'a Bond) -> Option<(Tie, &'a Section)> {
        let blocks = [b.a, b.b].map(|n| self.block.get(n as usize).copied().unwrap_or(NOBODY));
        let arms = blocks.map(|n| self.blocks.get(n as usize).map_or(DVec3::ZERO, |k| b.section.centre - k.1));
        (blocks[0] != blocks[1]).then(|| (Tie { blocks, arms, spring: self.spring(b) }, &b.section))
    }

    /// The stiffness of its blocks held to one another by these bonds.
    pub fn held_by<'a>(&self, bonds: impl Iterator<Item = &'a Bond>) -> Matrix {
        let mut diag = vec![[[0.0; 6]; 6]; self.blocks.len()];
        let mut off: Vec<(u32, u32, Block)> = vec![];
        for b in bonds {
            let Some(ends) = self.ends(b) else { continue };
            let k = self.spring(b);
            for e in ends.iter().flatten() {
                diag[e.block].iter_mut().flatten().zip(k.between(&e.arm, &e.arm, 1.0).iter().flatten()).for_each(|(a, b)| *a += b);
            }
            if let [Some(a), Some(b)] = &ends {
                off.push((a.block as u32, b.block as u32, k.between(&a.arm, &b.arm, -1.0)));
            }
        }
        (diag, off)
    }

    /// How soft each bond becomes under its own `weight`, where it was `soft`
    /// before, and how far that lets the blocks move; `stiff` is the matrix of
    /// it as it was built, under which they move by `x`. Where much is asked
    /// of a bond it gives, and what it carried goes round it, if there is a
    /// way round. The best of what comes of that is what counts: a wall that
    /// can be in balance with nothing asked too much does stand. (The method
    /// of elastic compensation, for what a structure bears at least.)
    fn ease(&self, stiff: &Light, soft: Vec<[f64; 3]>, cracked: &[bool], most: usize, weight: &[[f64; 6]], mut x: Far) -> (Vec<[f64; 3]>, Far) {
        let ties: Vec<_> = self.bonds.iter().map(|b| self.tie(b)).collect();
        let asked = |x: &[[f64; 6]], soft: &[[f64; 3]]| -> Vec<[f64; 3]> {
            let of = |i: usize| ties[i].as_ref().map_or([0.0; 3], |(t, s)| self.bonds[i].shares(&s.eased(&t.bears(x), &soft[i]), cracked[i]));
            (0..ties.len()).into_par_iter().with_min_len(256).map(of).collect()
        };
        let mut steps = 0;
        if soft.iter().flatten().any(|s| *s < 1.0) {
            steps += settle(stiff, &ties, &soft, weight, &mut x, most);
        }
        let mut now = soft.clone();
        let (mut best, mut least) = ((soft, x.clone()), f64::MAX);
        // what nothing else can bear a share of: softer or not, all of it
        // hangs on that bond, and the others are not to wait for it
        let mut alone = vec![[false; 3]; now.len()];
        let mut before: Vec<([f64; 3], [f64; 3])> = vec![];
        for _ in 0..ROUNDS {
            let mut usage = asked(&x, &now);
            // a crack that is pulled opens, and then nothing goes across it
            let open: Vec<bool> = cracked.iter().zip(&usage).map(|(cracked, usage)| *cracked && usage[0] >= APART).collect();
            for ((usage, open), soft) in usage.iter_mut().zip(&open).zip(&now) {
                if *open && *soft == [SOFTEST; 3] {
                    *usage = [0.0; 3];
                }
            }
            for (i, (soft, was)) in before.iter().enumerate() {
                for k in 0..3 {
                    let stays = now[i][k] < SOFTER * soft[k] && usage[i][k] > LEFT_TO_IT * was[k];
                    alone[i][k] = usage[i][k] > 1.0 && (alone[i][k] || stays);
                }
            }
            // the worst of each bond, of what others could bear
            let shared: Vec<f64> = usage.iter().zip(&alone).map(|(u, a)| (0..3).filter(|&k| !a[k]).map(|k| u[k]).fold(0.0, f64::max)).collect();
            let worst = shared.iter().copied().fold(0.0, f64::max);
            if worst < least {
                (best, least) = ((now.clone(), x.clone()), worst);
            }
            if worst <= EASED || steps >= most {
                break;
            }
            // as stiff as what carries just that much and has come as far; how
            // badly off the worst is round each block tells how far to go
            before = now.iter().copied().zip(usage.iter().copied()).collect();
            let mut round: Vec<f64> = vec![0.0; self.blocks.len()];
            let sides = |t: &Tie| t.blocks.into_iter().filter(|&b| b != NOBODY).map(|b| b as usize);
            for i in (0..now.len()).filter(|&i| !open[i]) {
                ties[i].iter().flat_map(|(t, _)| sides(t)).for_each(|b| round[b] = round[b].max(shared[i]));
            }
            for _ in 0..ROUND {
                let was = round.clone();
                for [a, b] in ties.iter().flatten().map(|(t, _)| t.blocks).filter(|t| !t.contains(&NOBODY)) {
                    let (a, b) = (a as usize, b as usize);
                    round[a] = round[a].max(FADES * was[b]);
                    round[b] = round[b].max(FADES * was[a]);
                }
            }
            for i in 0..now.len() {
                let Some((t, _)) = &ties[i] else { continue };
                if open[i] {
                    now[i] = [SOFTEST; 3];
                    continue;
                }
                let near = sides(t).map(|b| round[b]).fold(0.0, f64::max);
                for k in 0..3 {
                    let (usage, soft) = (usage[i][k], &mut now[i][k]);
                    let to = GIVES_AT.max(NEXT * if alone[i][k] { usage } else { near });
                    if usage > to {
                        *soft = (*soft * to / usage).max(SOFTEST);
                    } else if usage < GIVES_AT {
                        *soft = (*soft * GIVES_AT / usage).min(1.0);
                    }
                }
            }
            steps += settle(stiff, &ties, &now, weight, &mut x, most - steps);
        }
        best
    }

    /// What of these weights (where, newtons) lies on it, as near as is told
    /// apart: how many, and how much in all.
    pub fn lies_on(&self, weights: &[(Vec3, f64)]) -> (usize, i64) {
        let (lo, hi) = ((self.bricks.0 * BRICK).as_vec3(), ((self.bricks.1 + 1) * BRICK).as_vec3());
        let on = weights.iter().filter(|(p, _)| p.cmpge(lo).all() && p.cmple(hi).all());
        on.fold((0, 0), |(n, all), w| (n + 1, all + (w.1 / 20.0) as i64))
    }

    /// Work out what every load does to every bond.
    pub fn analyse(&self, world: &World, around: &Around) -> Analysis {
        let n = self.blocks.len();
        let mut load = vec![[[0.0; SWAY]; 6]; n];
        let mut total = [(DVec3::ZERO, DVec3::ZERO); CASES];
        let mut push = |node: u32, case: usize, at: DVec3, f: DVec3, load: &mut [[[f64; SWAY]; 6]]| {
            let b = self.block[node as usize] as usize;
            let m = (at - self.blocks[b].1).cross(f);
            for i in 0..3 {
                load[b][i][case] += f[i];
                load[b][3 + i][case] += m[i];
            }
            total[case].0 += f;
            total[case].1 += (at - self.foot).cross(f);
        };
        let mut heavy = |node: u32, case: usize, mass: f64, at: DVec3, load: &mut [[[f64; SWAY]; 6]]| {
            push(node, case, at, DVec3::NEG_Y * mass * G, load);
            push(node, SHAKE, at, DVec3::X * mass, load);
            push(node, SHAKE + 1, at, DVec3::Z * mass, load);
        };
        for (i, node) in self.nodes.iter().enumerate() {
            heavy(i as u32, WEIGHT, node.lump().mass, node.at(), &mut load);
        }
        for l in &self.burden {
            heavy(l.on, if l.leaf { WEIGHT } else { LOAD }, l.mass, l.at, &mut load);
        }
        for &(at, weight) in &around.weights {
            let cell = at.floor().as_ivec3();
            if let Some(i) = (0..=RES).find_map(|k| self.node_at(cell - IVec3::Y * k)) {
                heavy(i, LOAD, weight / G, at.as_dvec3() * CELL, &mut load);
            }
        }
        let (lo, hi) = self.bricks;
        let skin = (around.windy || around.wet || self.wet).then(|| Skin::new(world, lo, hi)).flatten();
        if let Some(skin) = &skin {
            let whose = |b: IVec3| {
                self.leaves.get(&b).copied().or_else(|| {
                    let brick = world.brick(b)?;
                    let carries = brick.bits_where(&crate::support::carries);
                    // (its first cell, and one from its middle)
                    let count = bits::count(&carries);
                    [0, count / 2].into_iter().find_map(|k| self.node_at(b * BRICK + bits::cells(carries).nth(k)?))
                })
            };
            skin.press(self.foot.y as f32, around.flow, whose, |i, p, at, f| {
                let case = match p {
                    Press::Wind(w) => WIND + w,
                    Press::Burst => BURST,
                    Press::Water => WATER,
                };
                push(i, case, at, f, &mut load);
            });
        }
        let stiff = vec![[1.0; 3]; self.bonds.len()];
        let matrix = self.held_by(self.bonds.iter());
        let factor = Factor::new(&self.plan, &matrix.0, &matrix.1);
        let weight: Far = load.iter().map(|b| b.map(|e| e[WEIGHT])).collect();
        factor.solve(&mut load);
        // (only what weighs on it for good makes it give: what comes and goes
        // finds it as stiff as it was built)
        let mut soft = stiff.clone();
        if !self.living {
            // (wood does not creep like mortar, and a branch has nowhere to)
            let was = around.soft.as_ref().map_or(stiff, |s| self.as_soft_as(s));
            let x;
            let mut cracked = vec![false; self.bonds.len()];
            around.cracked.iter().for_each(|&i| cracked[i as usize] = true);
            (soft, x) = self.ease(
                &Light::of(&factor),
                was,
                &cracked,
                STEPS[usize::from(around.soft.is_some())],
                &weight,
                load.iter().map(|b| b.map(|e| e[WEIGHT])).collect(),
            );
            load.iter_mut().flatten().zip(x.iter().flatten()).for_each(|(e, x)| e[WEIGHT] = *x);
        }
        // the shape it sways in is what a push along the axis bends it to
        let mut swayed = vec![[[0.0; 2]; 6]; n];
        let mut sway = [0.0; 2];
        for k in 0..2 {
            let to = 2 * k;
            let moved = |i: usize| DVec3::from_array(std::array::from_fn(|a| load[i][a][SHAKE + k]));
            // (Something small that hangs loosely swings by itself and not
            // with the rest: it is not what the whole of it sways like.)
            let mut far: Vec<(f64, f64)> = (0..n).map(|i| (moved(i).length(), self.blocks[i].0)).collect();
            far.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut half = 0.5 * far.iter().map(|f| f.1).sum::<f64>();
            let middle = far.iter().find(|f| {
                half -= f.1;
                half <= 0.0
            });
            let most = SWAYS * middle.map_or(0.0, |f| f.0);
            let moved = |i: usize| moved(i).clamp_length_max(most.max(1e-12));
            let (mut along, mut all) = (0.0, 0.0);
            for (i, b) in self.blocks.iter().enumerate() {
                along += b.0 * moved(i)[to];
                all += b.0 * moved(i).length_squared();
            }
            sway[k] = (along / all).sqrt();
            for (i, b) in self.blocks.iter().enumerate() {
                let f = moved(i) * b.0 * (along / all);
                (0..3).for_each(|a| swayed[i][a][k] = f[a]);
                total[SWAY + k].0 += f;
                total[SWAY + k].1 += (b.1 - self.foot).cross(f);
            }
        }
        factor.solve(&mut swayed);
        let mut out = Analysis {
            forces: Vec::with_capacity(self.bonds.len()),
            peak: Vec::with_capacity(self.bonds.len()),
            top: [0.0; CASES],
            sway,
            total,
            windy: skin.is_some(),
            soft: Arc::new(self.softened(&soft)),
        };
        for (b, soft) in self.bonds.iter().zip(&soft) {
            let k = self.spring(b);
            let ends = self.ends(b);
            let mut forces = [[0.0; 6]; CASES];
            let mut peak = [0.0; CASES];
            let mut grown = 1.0;
            for case in (0..CASES).filter(|_| ends.is_some()) {
                let x = |i: usize, a: usize| if case < SWAY { load[i][a][case] } else { swayed[i][a][case - SWAY] };
                let mut f = k.on(&stretch(ends.as_ref().expect("it was looked at"), x));
                if case == WEIGHT {
                    f = b.section.eased(&f, soft);
                }
                if case == WEIGHT && self.living {
                    let usage = b.section.usage(&f);
                    grown = b.section.greener();
                    if b.section.area < BRANCH_M2 {
                        let winds = (WIND..WIND + WINDS.len())
                            .map(|w| b.section.usage(&k.on(&stretch(ends.as_ref().expect("it was looked at"), |i, a| load[i][a][w]))));
                        grown *= (GROWN / usage).min(1.0 / (pressure(STORM, true) * winds.fold(0.0, f64::max))).min(1.0);
                    }
                }
                f = f.map(|f| f * grown);
                forces[case] = f.map(|f| f as f32);
                peak[case] = b.section.reach(&f) as f32;
                out.top[case] = out.top[case].max(peak[case]);
            }
            out.forces.push(forces);
            out.peak.push(peak);
        }
        // (they are looked at in every tick from now on)
        around.cracked.iter().for_each(|&i| _ = self.bed(i));
        out
    }

    /// The highest it reaches, metres.
    pub fn top(&self) -> f64 {
        f64::from(self.bricks.1.y + 1) * f64::from(BRICK_M)
    }
}
